"""段階2: 固定したピクセル数で、CCD座標を探索する。

候補ごとにTPとMLPを初期状態から学習し直す評価器を使い、次の順で進める。

1. **絞り込み** — 全画素から一様ランダムに選んだマスクを、各画素が
   ``COORD_SCREEN_APPEARANCES`` 回ほど登場するまで評価し、精度に効きそうな
   画素を ``COORD_CANDIDATE_POOL`` 個に絞る（ベイズ最適化ではない）
2. **ベイズ最適化（複数回）** — 絞った画素の中で、BayesianRidge代理モデルと
   UCB獲得関数による探索を、乱数シードを変えて ``COORD_BO_RUN_SEEDS`` の回数行う。
   各回の代理モデルは「絞り込みの結果＋その回の結果」だけで学習する
3. **再度のベイズ最適化** — 各回の上位マスクに含まれる画素を候補にし、もう一度探索する
4. **最終確認** — 評価値の上位マスクを、探索に使っていない試行で学習し直し、
   検証精度の平均が最大のマスクを推奨座標とする

1つのマスクの評価値は、``COORD_EVAL_TRIALS`` の試行（初期TPと学習の乱数）で
学習した検証精度の平均。同じマスクは二度学習しない（``evaluations.jsonl``）。

途中で止まっても、同じ結果ディレクトリで呼び直せば続きから再開する。
ベイズ最適化は各反復の後に乱数の状態を保存するので、止めなかった場合と同じ
順番でマスクが選ばれる。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from . import config
from .coordinate_optimization import (
    MaskEvaluation,
    _build_frequency_prior,
    _design_matrix,
    _proposal_masks,
    _random_mask,
)
from .result_files import (
    EXCEL_DIR_NAME,
    append_jsonl,
    describe,
    format_stats,
    pct,
    read_jsonl,
    write_excel_csv,
    write_excel_readme,
)


@dataclass(frozen=True)
class PipelineSettings:
    """座標探索の規模と乱数。値は :meth:`from_config` で config から読む。"""

    screen_appearances: int
    candidate_pool: int
    screen_seed: int
    elite_fraction: float
    prior_mix: float
    bo_evaluations: int
    bo_initial_ratio: tuple
    bo_run_seeds: tuple
    ucb_beta: float
    proposal_pool: int
    rebo_top_per_run: int
    rebo_evaluations: int
    rebo_seed: int
    final_top_masks: int

    @classmethod
    def from_config(cls):
        return cls(
            screen_appearances=config.COORD_SCREEN_APPEARANCES,
            candidate_pool=config.COORD_CANDIDATE_POOL,
            screen_seed=config.COORD_SCREEN_SEED,
            elite_fraction=config.PIXEL_COORD_ELITE_FRACTION,
            prior_mix=config.PIXEL_COORD_PRIOR_MIX,
            bo_evaluations=config.COORD_BO_EVALUATIONS,
            bo_initial_ratio=tuple(config.COORD_BO_INITIAL_RATIO),
            bo_run_seeds=tuple(config.COORD_BO_RUN_SEEDS),
            ucb_beta=config.PIXEL_COORD_UCB_BETA,
            proposal_pool=config.PIXEL_COORD_PROPOSAL_POOL_SIZE,
            rebo_top_per_run=config.COORD_REBO_TOP_PER_RUN,
            rebo_evaluations=config.COORD_REBO_EVALUATIONS,
            rebo_seed=config.COORD_REBO_SEED,
            final_top_masks=config.COORD_FINAL_TOP_MASKS,
        )

    @property
    def bo_initial(self):
        """ベイズ最適化1回のうち、初期のランダムなマスクの数。"""
        a, b = self.bo_initial_ratio
        return round(self.bo_evaluations * a / (a + b))

    def screen_masks(self, available_pixels, input_pixels):
        """絞り込みで評価するマスクの数。"""
        return math.ceil(self.screen_appearances * available_pixels / input_pixels)

    def planned_masks(self, available_pixels, input_pixels):
        """最終確認より前に評価する（最大の）マスク数。"""
        return (self.screen_masks(available_pixels, input_pixels)
                + len(self.bo_run_seeds) * self.bo_evaluations + self.rebo_evaluations)

    def as_dict(self):
        return asdict(self)

    def validate(self, available_pixels, input_pixels):
        """規模と乱数の設定が、探索を最後まで進められる値かを検査する。"""
        positive = {
            "COORD_SCREEN_APPEARANCES": self.screen_appearances,
            "COORD_BO_EVALUATIONS": self.bo_evaluations,
            "PIXEL_COORD_PROPOSAL_POOL_SIZE": self.proposal_pool,
            "COORD_REBO_TOP_PER_RUN": self.rebo_top_per_run,
            "COORD_FINAL_TOP_MASKS": self.final_top_masks,
        }
        for name, value in positive.items():
            if value < 1:
                raise ValueError(f"{name} は1以上にしてください: {value}")
        if self.rebo_evaluations < 0:
            raise ValueError("COORD_REBO_EVALUATIONS は0以上にしてください")
        if not self.bo_run_seeds:
            raise ValueError("COORD_BO_RUN_SEEDS に1つ以上のシードを入れてください")
        if min(self.bo_initial_ratio) < 0 or self.bo_initial < 1:
            raise ValueError("COORD_BO_INITIAL_RATIO は、初期のマスクが1つ以上になる比にしてください")
        if not 0 < self.elite_fraction <= 1 or not 0 <= self.prior_mix <= 1:
            raise ValueError("PIXEL_COORD_ELITE_FRACTION と PIXEL_COORD_PRIOR_MIX は0〜1にしてください")
        if self.ucb_beta < 0:
            raise ValueError("PIXEL_COORD_UCB_BETA は0以上にしてください")
        if not config.NUM_CLASSES <= input_pixels < self.candidate_pool <= available_pixels:
            raise ValueError("クラス数 ≤ ピクセル数 < 候補画素数 ≤ CCD画素数 にしてください")


@dataclass(frozen=True)
class MaskScore:
    """1つのマスクの評価値（試行ごとの検証精度の平均）。"""

    columns: tuple
    validation_accuracy: float
    trial_accuracies: tuple


class ScoreCache:
    """マスクの評価値を ``evaluations.jsonl`` に残し、同じマスクを二度学習しない。"""

    def __init__(self, evaluator, trials, path):
        self.evaluator = evaluator
        self.trials = trials
        self.path = path
        self.scores = {}
        for record in read_jsonl(path):
            key = tuple(record["key"])
            self.scores[key] = MaskScore(key, record["validation_accuracy"],
                                         tuple(record["trial_accuracies"]))

    def score(self, columns, label):
        """マスクの評価値と、キャッシュから取ったかどうかを返す。"""
        key = tuple(sorted(int(value) for value in columns))
        if key in self.scores:
            return self.scores[key], True
        results = [self.evaluator.evaluate_trial(key, trial) for trial in self.trials]
        accuracies = tuple(r.validation_accuracy for r in results)
        score = MaskScore(key, float(np.mean(accuracies)), accuracies)
        self.scores[key] = score
        append_jsonl(self.path, {
            "key": list(key), "phase": label,
            "validation_accuracy": score.validation_accuracy,
            "trial_accuracies": list(accuracies),
            "seconds": round(sum(r.seconds for r in results), 1),
        })
        print(f"[COORD] {label}: 評価値={score.validation_accuracy * 100:.2f}%  "
              f"（{' / '.join(f'{a * 100:.2f}' for a in accuracies)}）"
              f"{self.evaluator.progress_note()}")
        return score, False


def run_screening(cache, settings, available_pixels, input_pixels):
    """全画素からランダムなマスクを評価し、候補画素と事前重みを返す。"""
    rng = np.random.default_rng(settings.screen_seed)
    full_pool = np.arange(available_pixels)
    n_masks = settings.screen_masks(available_pixels, input_pixels)
    masks = [_random_mask(rng, full_pool, input_pixels) for _ in range(n_masks)]
    counts = np.zeros(available_pixels, dtype=int)
    for mask in masks:
        counts[list(mask)] += 1
    print(f"[COORD] 絞り込み: マスク{n_masks}個  各画素の登場回数 "
          f"最小{counts.min()} / 平均{counts.mean():.1f} / 最大{counts.max()}  "
          f"一度も登場しない画素 {int((counts == 0).sum())}個")

    evaluations = [
        cache.score(mask, f"絞り込み {index}/{n_masks}")[0]
        for index, mask in enumerate(masks, start=1)
    ]
    pool, frequency_prior, n_elite = _build_frequency_prior(
        evaluations, available_pixels, settings.candidate_pool,
        settings.elite_fraction, (), 1.0, rng,
    )
    prior = settings.prior_mix * frequency_prior + (1 - settings.prior_mix) / len(pool)
    print(f"[COORD] 上位{n_elite}マスクの傾向から候補画素を{len(pool)}個に絞りました")
    return evaluations, pool, prior / prior.sum()


def run_bayesian_optimization(cache, *, label, log_path, pool, prior, input_pixels,
                              seed, n_initial, n_sequential, ucb_beta, proposal_pool,
                              base_evaluations=(), seed_evaluations=()):
    """候補画素の中でベイズ最適化を1回行い、この回で評価したマスクを返す。

    Args:
        base_evaluations: 代理モデルの学習データにだけ加える評価（絞り込みの結果）。
        seed_evaluations: この回の評価として最初から含める評価（再度の最適化の出発点）。

    Returns:
        list[MaskScore]: ``seed_evaluations`` とこの回で評価したマスク（評価順）。
    """
    from sklearn.linear_model import BayesianRidge

    rng = np.random.default_rng(seed)
    lookup = {int(pixel): index for index, pixel in enumerate(pool)}
    run_evaluations = list(seed_evaluations)
    history = read_jsonl(log_path)
    for record in history:
        run_evaluations.append(cache.scores[tuple(record["key"])])
    if history:
        rng.bit_generator.state = history[-1]["rng_state"]
        print(f"[COORD] {label}: {len(history)}反復まで済んでいるため、続きから再開します")

    base = list(base_evaluations)
    base_x = _design_matrix(base, lookup)
    run_x = _design_matrix(run_evaluations, lookup)
    total = n_initial + n_sequential
    for step in range(len(history) + 1, total + 1):
        if step <= n_initial:
            stage = "initial"
            columns = _random_mask(rng, pool, input_pixels, prior)
        else:
            stage = "sequential"
            data = base + run_evaluations
            model = BayesianRidge().fit(
                np.vstack([base_x, run_x]),
                [item.validation_accuracy for item in data],
            )
            best = max(run_evaluations, key=lambda item: item.validation_accuracy)
            proposals = _proposal_masks(
                rng, pool, prior, input_pixels, proposal_pool,
                {item.columns for item in data}, best.columns,
            )
            if not proposals:
                print(f"[WARN] {label}: 未評価のマスクを作れなくなったため、"
                      f"{step - 1}反復で終了します")
                break
            candidates = [MaskEvaluation(columns, 0.0) for columns in proposals]
            mean, std = model.predict(_design_matrix(candidates, lookup), return_std=True)
            columns = proposals[int(np.argmax(mean + ucb_beta * std))]
        score, from_cache = cache.score(columns, f"{label} {step}/{total}")
        run_evaluations.append(score)
        run_x = np.vstack([run_x, _design_matrix([score], lookup)])
        append_jsonl(log_path, {
            "step": step, "stage": stage, "key": list(score.columns),
            "validation_accuracy": score.validation_accuracy,
            "from_cache": from_cache, "rng_state": rng.bit_generator.state,
        })
    best = max(run_evaluations, key=lambda item: item.validation_accuracy)
    print(f"[COORD] {label} 完了: 最良の評価値 {best.validation_accuracy * 100:.2f}%")
    return run_evaluations


def top_unique(evaluations, n):
    """評価値の高い順に、重複のないマスクを最大 ``n`` 個返す。"""
    seen = set()
    ranked = []
    for item in sorted(evaluations, key=lambda e: (-e.validation_accuracy, e.columns)):
        if item.columns not in seen:
            seen.add(item.columns)
            ranked.append(item)
        if len(ranked) == n:
            break
    return ranked


def run_final_check(evaluator, candidates, trials, log_path):
    """上位マスクを未使用の試行で学習し直し、マスクごとの試行結果を返す。"""
    done = {(tuple(r["key"]), r["trial_index"]): r for r in read_jsonl(log_path)}
    results = []
    for rank, candidate in enumerate(candidates, start=1):
        records = []
        for trial in trials:
            record = done.get((candidate.columns, trial.index))
            if record is None:
                result = evaluator.evaluate_trial(candidate.columns, trial, with_test=True)
                record = {
                    "key": list(candidate.columns), "trial_index": trial.index,
                    "validation_accuracy": result.validation_accuracy,
                    "test_accuracy": result.test_accuracy,
                    "seconds": round(result.seconds, 1),
                }
                append_jsonl(log_path, record)
                print(f"[FINAL] 候補{rank} 試行{trial.index}: "
                      f"検証={result.validation_accuracy * 100:.2f}%"
                      f"{evaluator.progress_note()}")
            records.append(record)
        validation = describe(r["validation_accuracy"] for r in records)
        test = describe(r["test_accuracy"] for r in records)
        print(f"[FINAL] 候補{rank}（探索中の評価値 {candidate.validation_accuracy * 100:.2f}%）: "
              f"検証 {format_stats(validation)} / テスト {format_stats(test)}")
        results.append((candidate, validation, test))
    return results


def run_coordinate_pipeline(evaluator, input_pixels, settings, eval_trials,
                            final_trials, results_dir):
    """絞り込みから最終確認までを行い、推奨座標（昇順タプル）を返す。"""
    available = evaluator.available_pixels
    settings.validate(available, input_pixels)
    cache = ScoreCache(evaluator, eval_trials, results_dir / "evaluations.jsonl")

    print("[FLOW] 1/4 全画素からのランダムな評価で候補画素を絞り込み")
    screening, pool, prior = run_screening(cache, settings, available, input_pixels)

    print(f"[FLOW] 2/4 ベイズ最適化を{len(settings.bo_run_seeds)}回")
    n_initial = settings.bo_initial
    runs = []
    for number, seed in enumerate(settings.bo_run_seeds, start=1):
        runs.append(run_bayesian_optimization(
            cache, label=f"BO{number}", log_path=results_dir / f"bo_run_{number}.jsonl",
            pool=pool, prior=prior, input_pixels=input_pixels, seed=seed,
            n_initial=n_initial, n_sequential=settings.bo_evaluations - n_initial,
            ucb_beta=settings.ucb_beta, proposal_pool=settings.proposal_pool,
            base_evaluations=screening,
        ))

    print("[FLOW] 3/4 各回の上位マスクの画素で、再度のベイズ最適化")
    tops = [top_unique(run, settings.rebo_top_per_run) for run in runs]
    starting = top_unique([item for top in tops for item in top],
                          len(runs) * settings.rebo_top_per_run)
    counts = {}
    for item in starting:
        for pixel in item.columns:
            counts[pixel] = counts.get(pixel, 0) + 1
    pool2 = np.array(sorted(counts))
    rebo = []
    if len(pool2) <= input_pixels:
        print(f"[WARN] 上位マスクの画素が{len(pool2)}個しかないため、再度の最適化を省略します")
    else:
        weights = np.array([counts[int(pixel)] for pixel in pool2], dtype=float)
        prior2 = (settings.prior_mix * weights / weights.sum()
                  + (1 - settings.prior_mix) / len(pool2))
        print(f"[COORD] 再度の最適化: 上位{len(starting)}マスクから候補画素{len(pool2)}個")
        rebo = run_bayesian_optimization(
            cache, label="再BO", log_path=results_dir / "rebo.jsonl",
            pool=pool2, prior=prior2 / prior2.sum(), input_pixels=input_pixels,
            seed=settings.rebo_seed, n_initial=0, n_sequential=settings.rebo_evaluations,
            ucb_beta=settings.ucb_beta, proposal_pool=settings.proposal_pool,
            seed_evaluations=starting,
        )

    print(f"[FLOW] 4/4 上位{settings.final_top_masks}マスクを、探索に使っていない"
          f"{len(final_trials)}試行で学習し直して最終確認")
    candidates = top_unique([item for run in runs for item in run] + rebo,
                            settings.final_top_masks)
    final = run_final_check(evaluator, candidates, final_trials,
                            results_dir / "final.jsonl")
    selected = max(final, key=lambda row: row[1].mean)[0]

    write_tables(results_dir / EXCEL_DIR_NAME, screening, runs, rebo, starting,
                 final, selected, input_pixels, settings)
    return selected.columns


def write_tables(excel_dir, screening, runs, rebo, starting, final, selected,
                 input_pixels, settings):
    """座標探索の経過と結果を、Excelでグラフにしやすい表として書く。"""
    series = [(f"BO{number}", run) for number, run in enumerate(runs, start=1)]
    if len(rebo) > len(starting):
        # 再度の最適化は出発点の上位マスクを除き、この回で評価した分だけを並べる。
        series.append(("再BO", rebo[len(starting):]))
    length = max(len(run) for _, run in series)
    progress = []
    best = {name: 0.0 for name, _ in series}
    if "再BO" in best:
        best["再BO"] = max(item.validation_accuracy for item in starting)
    for step in range(length):
        row = [step + 1]
        for name, run in series:
            if step < len(run):
                best[name] = max(best[name], run[step].validation_accuracy)
                row += [pct(run[step].validation_accuracy), pct(best[name])]
            else:
                row += [None, None]
        progress.append(row)
    write_excel_csv(
        excel_dir / "bo_progress.csv",
        ["評価回数"] + [f"{name}_{kind}[%]" for name, _ in series
                        for kind in ("評価値", "それまでの最良")],
        progress,
    )
    write_excel_csv(
        excel_dir / "screening_distribution.csv", ["マスク番号", "評価値[%]"],
        [[index, pct(item.validation_accuracy)]
         for index, item in enumerate(screening, start=1)],
    )

    bests = [(name, max(run, key=lambda e: e.validation_accuracy)) for name, run in series]
    n_trials = len(bests[0][1].trial_accuracies)
    run_best_rows = []
    for name, item in bests:
        stats = describe(item.trial_accuracies)
        run_best_rows.append([name, pct(stats.mean), pct(stats.sd), pct(stats.se)]
                             + [pct(a) for a in item.trial_accuracies])
    write_excel_csv(
        excel_dir / "run_best.csv",
        ["回", "最良の評価値[%]", "標準偏差[%]", "標準誤差[%]"]
        + [f"学習{index}[%]" for index in range(1, n_trials + 1)],
        run_best_rows,
    )

    run_sets = [set(max(run, key=lambda e: e.validation_accuracy).columns) for run in runs]
    chance = round(input_pixels ** 2 / settings.candidate_pool, 1)
    write_excel_csv(
        excel_dir / "run_overlap.csv",
        ["回"] + [f"BO{n}" for n in range(1, len(runs) + 1)] + ["偶然の目安[画素]"],
        [[f"BO{i}"] + [len(a & b) for b in run_sets] + [chance]
         for i, a in enumerate(run_sets, start=1)],
    )

    size = config.CCD_SIZE
    grid = np.zeros((size, size), dtype=int)
    for item in starting:
        for pixel in item.columns:
            grid[pixel // size, pixel % size] += 1
    write_excel_csv(
        excel_dir / "pixel_selection_map.csv",
        ["行"] + [f"列{col}" for col in range(size)],
        [[row] + grid[row].tolist() for row in range(size)],
    )

    write_excel_csv(
        excel_dir / "final_candidates.csv",
        ["順位", "探索中の評価値[%]",
         "検証精度_平均[%]", "検証精度_標準偏差[%]", "検証精度_標準誤差[%]",
         "テスト精度_平均[%]", "テスト精度_標準偏差[%]", "テスト精度_標準誤差[%]",
         "採用(1/0)"],
        [[rank, pct(candidate.validation_accuracy),
          pct(val.mean), pct(val.sd), pct(val.se),
          pct(test.mean), pct(test.sd), pct(test.se),
          int(candidate.columns == selected.columns)]
         for rank, (candidate, val, test) in enumerate(final, start=1)],
    )
    write_excel_readme(excel_dir, [
        ("bo_progress.csv", "ベイズ最適化の各回の評価値と、それまでの最良値の推移",
         "散布図（直線）で「それまでの最良」を回ごとに重ね、探索が進んでいるかを見る"),
        ("screening_distribution.csv", "絞り込みで評価したランダムなマスクの評価値",
         "ヒストグラムで、ランダムな座標の精度の分布を見る"),
        ("run_best.csv", "各回の最良マスクの評価値（平均・標準偏差・標準誤差）と試行ごとの値",
         "縦棒グラフ＋標準誤差の誤差範囲"),
        ("run_overlap.csv", "各回の最良マスクどうしの重なり画素数と、偶然の目安",
         "表のまま、条件付き書式（カラースケール）で色を付ける"),
        ("pixel_selection_map.csv", "各回の上位マスクに、CCDの各画素が入った回数",
         "表のまま、条件付き書式（カラースケール）でCCD上の分布を見る"),
        ("final_candidates.csv", "最終確認の候補ごとの検証精度・テスト精度と採用したマスク",
         "縦棒グラフ＋標準誤差の誤差範囲"),
    ])
