"""段階1: MLPに入力するピクセル数の最適化。

2つの工程に分かれる。

1. 実行（:func:`run_pixel_counts`）: 指定した範囲の全ピクセル数について、
   決められた試行をすべて学習し、精度を ``runs.jsonl`` へ1回ずつ追記する。
   範囲を分ければ、複数のPCで同時に進められる。
2. 選択（:func:`summarize_counts` と :func:`select_pixel_count`）:
   全範囲の学習が終わってから結果をまとめ、要求精度を当てはめる。
   **全試行で要求精度を満たす最小のピクセル数** を最適なピクセル数とする。

試行 i では、どのピクセル数でも同じ初期TP・学習の乱数・座標の並び順を使う。
座標は :func:`~modules_basic.pixel_optimization.subset_columns` で作るので、
少ないピクセル数の座標は多いピクセル数の座標に含まれる
（72画素の座標 ⊂ 120画素の座標）。

この工程は光学系に依存せず、評価器を引数で受け取る。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .pixel_optimization import subset_columns
from .result_files import append_jsonl, describe, format_stats, read_jsonl


def pixel_counts(minimum, maximum, step):
    """``minimum`` から ``step`` 刻みのピクセル数の列。``maximum`` は必ず含める。"""
    if not 1 <= minimum <= maximum:
        raise ValueError(f"1 ≤ 下限 ≤ 上限 にしてください: 下限={minimum}, 上限={maximum}")
    if step < 1:
        raise ValueError(f"刻みは1以上にしてください: {step}")
    counts = list(range(minimum, maximum + 1, step))
    if counts[-1] != maximum:
        counts.append(maximum)
    return counts


def run_pixel_counts(evaluator, counts, trials, runs_path):
    """全ピクセル数 × 全試行を学習し、1回ごとに ``runs_path`` へ追記する。

    ``runs_path`` に記録済みの（ピクセル数, 試行）は飛ばすので、
    途中で止まっても同じ呼び出しで続きから再開できる。
    """
    done = {
        (record["input_pixels"], record["trial_index"])
        for record in read_jsonl(runs_path)
    }
    for count in counts:
        for trial in trials:
            if (count, trial.index) in done:
                continue
            columns = subset_columns(evaluator.available_pixels, count, trial.pixel_seed)
            result = evaluator.evaluate_trial(columns, trial, with_test=True)
            append_jsonl(runs_path, {
                "input_pixels": count,
                "trial_index": trial.index,
                "phase_seed": trial.phase_seed,
                "training_seed": trial.training_seed,
                "pixel_seed": trial.pixel_seed,
                "validation_accuracy": result.validation_accuracy,
                "test_accuracy": result.test_accuracy,
                "cluster_partition_id": result.cluster_partition_id,
                "seconds": round(result.seconds, 1),
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            })
            print(
                f"[COUNT] N={count}  試行{trial.index}: "
                f"検証={result.validation_accuracy * 100:.2f}%  "
                f"time={result.seconds:.0f}s{evaluator.progress_note()}"
            )
        records = [r for r in read_jsonl(runs_path) if r["input_pixels"] == count]
        stats = describe(r["validation_accuracy"] for r in records)
        print(f"[COUNT] N={count} 完了: 検証精度 {format_stats(stats)}  "
              f"最低 {stats.min * 100:.2f}%")


@dataclass(frozen=True)
class CountSummary:
    """1つのピクセル数の全試行の集計。精度はすべて0〜1。"""

    input_pixels: int
    validation_by_trial: dict
    test_by_trial: dict
    complete: bool

    @property
    def validation(self):
        return describe(self.validation_by_trial.values())

    @property
    def test(self):
        values = [v for v in self.test_by_trial.values() if v is not None]
        return describe(values) if values else None

    @property
    def worst_trial(self):
        """検証精度が最も低かった試行の番号。"""
        return min(self.validation_by_trial, key=self.validation_by_trial.get)

    @property
    def third_lowest(self):
        """検証精度の下から3番目（試行が3回未満なら ``None``）。"""
        values = sorted(self.validation_by_trial.values())
        return values[2] if len(values) >= 3 else None


def summarize_counts(records, trial_indices):
    """``runs.jsonl`` の記録をピクセル数ごとにまとめる（昇順）。

    同じ（ピクセル数, 試行）が複数あれば最初のものを使う。
    ``trial_indices`` の試行がすべて揃っていれば ``complete``。
    """
    validation = {}
    test = {}
    duplicates = 0
    for record in records:
        count = record["input_pixels"]
        trial = record["trial_index"]
        if trial in validation.setdefault(count, {}):
            duplicates += 1
            continue
        validation[count][trial] = record["validation_accuracy"]
        test.setdefault(count, {})[trial] = record.get("test_accuracy")
    if duplicates:
        print(f"[WARN] 同じ（ピクセル数, 試行）の記録が{duplicates}件重複していたため、"
              "最初の記録を使いました")
    required = set(trial_indices)
    return [
        CountSummary(
            input_pixels=count,
            validation_by_trial=validation[count],
            test_by_trial=test[count],
            complete=required <= set(validation[count]),
        )
        for count in sorted(validation)
    ]


#: :func:`select_pixel_count` が返す判定。
PASSED, FAILED, INCOMPLETE = "合格", "不合格", "未完了"


def select_pixel_count(summaries, required_accuracy, planned_counts=()):
    """全試行で要求精度を満たす最小のピクセル数を選ぶ。

    判定は次の3つ。

    * 合格 — 全試行が揃い、最低値 ≥ 要求精度
    * 不合格 — 要求精度を下回った試行が1つでもある（残りの試行によらない）
    * 未完了 — 試行が揃っておらず、まだ下回った試行もない。予定していたのに
      記録が1つも無いピクセル数（``planned_counts``）もここに入る

    偶然合格した点を選ばないよう、**それより大きいピクセル数もすべて合格している**
    最小のピクセル数を選ぶ。大きい方から見ていき、未完了に当たったら決められないので
    選ばない（その上の合格を「未完了がなければの候補」として返す）。

    Args:
        summaries (list[CountSummary]): :func:`summarize_counts` の結果。
        required_accuracy (float): 要求精度（0〜1）。
        planned_counts (Iterable[int]): 実行予定だったピクセル数（``settings.json``）。

    Returns:
        tuple: ``(判定, 最適なピクセル数, 判断を止めた未完了のピクセル数, 候補)``。
        判定はピクセル数 → 合格/不合格/未完了 の辞書。最適なピクセル数は、
        最大のピクセル数が不合格のとき、または未完了で止まったとき ``None``。
    """
    by_count = {summary.input_pixels: summary for summary in summaries}
    status = {}
    for count in sorted(set(by_count) | set(planned_counts)):
        summary = by_count.get(count)
        if summary is not None and summary.validation.min < required_accuracy:
            status[count] = FAILED
        elif summary is not None and summary.complete:
            status[count] = PASSED
        else:
            status[count] = INCOMPLETE

    candidate = None
    for count in sorted(status, reverse=True):
        if status[count] == FAILED:
            return status, candidate, None, candidate
        if status[count] == INCOMPLETE:
            return status, None, count, candidate
        candidate = count
    return status, candidate, None, candidate
