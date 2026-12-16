"""初期TPの強度で入力ピクセルを選ぶ方式を、ランダム座標と比べる（simモード専用）。

学習前にその試行の初期TPで訓練画像を撮り、Fisher 比の高いCCD画素をMLPの入力に
する方式（:mod:`modules_basic.initial_tp_selection`）が、ランダム座標より速く・
安定して学習できるかを確かめる。計画は ``c-SPSA/plans/initial_tp_pixel_selection.md``。

判断は検証精度で行い、テスト精度は記録だけにする（段階1・2と同じ）::

    # E1：52画素で方式を比べる（エポックごとの検証精度も記録）
    uv run python c-SPSA\\scripts\\compare_pixel_selection.py --pixels 52 --methods random,fisher_top,fisher_dist,fisher_pair,fisher_mismatch --track-validation

    # E2：ピクセル数を変える（試行は段階1と同じ 1〜30）
    uv run python c-SPSA\\scripts\\compare_pixel_selection.py --pixels 12,20,28,36,44,52,60 --methods random,fisher_dist --trials 1-30

    # 止まったとき（条件は settings.json から読む）
    uv run python c-SPSA\\scripts\\compare_pixel_selection.py --resume c-SPSA\\results\\<結果フォルダ>

1回の学習が終わるたびに ``runs.jsonl`` へ追記するので、止まっても済んだ学習は
繰り返さない。試行ごとに全方式・全画素数をそろえてから次の試行へ進むので、
途中で止めても比べられる組がそろった状態で残る。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from modules_basic import config
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.execution_log import print_reproduction_block, run_with_log
from modules_basic.initial_tp_selection import (
    FISHER_METHODS,
    METHODS,
    InitialTpSelector,
    fisher_scores,
    selection_images,
)
from modules_basic.mask_evaluators import JointTpEvaluator, JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result
from modules_basic.pixel_count_search import PASSED, select_pixel_count, summarize_counts
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.result_files import (
    EXCEL_DIR_NAME,
    append_jsonl,
    describe,
    learning_conditions,
    load_settings,
    new_results_dir,
    prepare_settings,
    read_jsonl,
    write_excel_csv,
    write_excel_readme,
)
from modules_basic.trials import check_trial_groups, make_trials, trial_table

#: 速さ（初めて届いたエポック）と、必要な画素数（H3）の基準にする検証精度。
TARGET_ACCURACY = 0.95

#: 対応のある差の信頼区間の水準。
CONFIDENCE = 0.95

#: 基準の方式。差はすべて「方式 − この方式」で出す。
BASELINE = "random"


# ============================================================
# 引数
# ============================================================

def parse_int_list(text):
    """``52`` や ``12,20,28`` を整数のリストにする。"""
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"整数をカンマ区切りで指定してください: {text}") from exc
    if not values:
        raise argparse.ArgumentTypeError("1つ以上指定してください")
    return values


def parse_trials(text):
    """``41-60``、``1,3,5``、``1-30,41`` のような試行番号の指定を展開する。"""
    indices = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                low, high = (int(value) for value in part.split("-", 1))
                if high < low:
                    raise ValueError
                indices.extend(range(low, high + 1))
            else:
                indices.append(int(part))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"試行番号の指定が読めません: {part}") from exc
    if not indices:
        raise argparse.ArgumentTypeError("試行番号を1つ以上指定してください")
    return indices


def parse_methods(text):
    methods = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"不明な方式です: {', '.join(unknown)}（使えるもの: {', '.join(METHODS)}）")
    if len(set(methods)) != len(methods):
        raise argparse.ArgumentTypeError(f"方式が重複しています: {text}")
    return methods


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pixels", type=parse_int_list, help="入力画素数（カンマ区切り、既定 52）")
    parser.add_argument("--methods", type=parse_methods,
                        help=f"方式（カンマ区切り、既定 random,fisher_dist）。使えるもの: {', '.join(METHODS)}")
    parser.add_argument("--trials", type=parse_trials,
                        help="試行番号（例 41-60、1-30。既定 config.SELECTION_COMPARISON_TRIALS）")
    parser.add_argument("--min-dist", type=int,
                        help=f"間隔 [px]（既定 {config.SELECTION_MIN_DIST}）")
    parser.add_argument("--selection-images", type=int,
                        help=f"選ぶのに使う画像の枚数/クラス（既定 {config.SELECTION_IMAGES_PER_CLASS}）")
    parser.add_argument("--track-validation", action="store_true",
                        help="エポックごとに検証精度を測る（撮影が増える）")
    parser.add_argument("--optimized-mask", type=Path,
                        help="optimized 方式に使う段階2の結果フォルダ（coordinate_search_…）")
    parser.add_argument("--resume", type=Path, help="途中で止まった結果フォルダ")
    parser.add_argument("--threads", type=int,
                        help="PyTorchのCPUスレッド数。1台で複数を同時に動かすときに分け合う")
    args = parser.parse_args(argv)
    if args.resume is not None:
        given = [name for name in ("pixels", "methods", "trials", "min_dist",
                                   "selection_images", "optimized_mask")
                 if getattr(args, name) is not None]
        if given or args.track_validation:
            parser.error("--resume では条件を指定できません（settings.json の条件を使います）")
    return args


def options_from_args(args):
    """引数（と config の既定値）から、この実行の条件を決める。"""
    methods = args.methods or ["random", "fisher_dist"]
    counts = sorted(set(args.pixels or [52]))
    optimized = None
    if "optimized" in methods:
        if args.optimized_mask is None:
            raise ValueError("optimized 方式には --optimized-mask が必要です")
        result = load_pixel_optimization_result(args.optimized_mask)
        optimized = {"results": str(result.results_dir),
                     "columns": [int(c) for c in result.pixel_indices]}
        wrong = [n for n in counts if n != len(optimized["columns"])]
        if wrong:
            raise ValueError(f"段階2の採用マスクは {len(optimized['columns'])} 画素です。"
                             f"--pixels {wrong} とは比べられません")
    elif args.optimized_mask is not None:
        raise ValueError("--optimized-mask は optimized 方式と一緒に指定してください")
    return {
        "methods": methods,
        "pixel_counts": counts,
        "trial_indices": list(args.trials or config.SELECTION_COMPARISON_TRIALS),
        "min_dist": config.SELECTION_MIN_DIST if args.min_dist is None else args.min_dist,
        "selection_images_per_class": (config.SELECTION_IMAGES_PER_CLASS
                                       if args.selection_images is None
                                       else args.selection_images),
        "mismatch_seed_offset": config.SELECTION_MISMATCH_SEED_OFFSET,
        "track_validation": bool(args.track_validation),
        "optimized": optimized,
    }


# ============================================================
# 学習前後の点数（H5）
# ============================================================

def _ranks(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values))
    return ranks


def spearman(a, b):
    """順位相関（同順位は出現順で決める。連続値なので同順位はほぼ無い）。"""
    ra, rb = _ranks(np.asarray(a)), _ranks(np.asarray(b))
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else float("nan")


def score_metrics(columns, initial, final):
    """選んだ画素の学習前後の点数と、全画素の点数の変わり方をまとめる。

    Args:
        columns (Sequence[int]): MLPへ入力した画素。
        initial (numpy.ndarray): その試行の初期TP（学習の出発点）での全画素の F(p)。
        final (numpy.ndarray): 学習後のTPでの全画素の F(p)。
    """
    index = np.asarray(columns, dtype=np.int64)
    n = len(index)
    top_initial = set(np.argsort(-initial, kind="stable")[:n].tolist())
    top_final = set(np.argsort(-final, kind="stable")[:n].tolist())
    return {
        "selected_initial_mean": float(initial[index].mean()),
        "selected_final_mean": float(final[index].mean()),
        "selected_ratio_initial": float(initial[index].mean() / initial.mean()),
        "selected_ratio_final": float(final[index].mean() / final.mean()),
        "spearman_initial_final": spearman(initial, final),
        "top_overlap": len(top_initial & top_final),
    }


# ============================================================
# 実行
# ============================================================

def run_key(method, count, trial_index):
    return method, int(count), int(trial_index)


def selection_dir(results_dir, trial_index, method, count):
    return results_dir / "selection" / f"trial{trial_index}_{method}_N{count}"


def device_name():
    if config.DEVICE.type == "cuda":
        return torch.cuda.get_device_name(config.DEVICE)
    return config.DEVICE.type


def run_comparison(evaluator, optical, images, labels, trials, options, results_dir):
    """全試行 × 全画素数 × 全方式を学習し、1回ごとに ``runs.jsonl`` へ追記する。

    方式ごとの画素は、学習の乱数を固定する（``evaluate_trial`` の中の
    ``seed_everything``）より前に選び終える。選択は乱数を使わないので、
    どの方式も同じ試行なら初期TP・学習の乱数・クラスタ分割が同じになる。
    """
    runs_path = results_dir / "runs.jsonl"
    done = {run_key(r["method"], r["input_pixels"], r["trial_index"])
            for r in read_jsonl(runs_path)}
    batch_size = evaluator.settings.eval_batch_size
    optimized = options["optimized"]

    for trial in trials:
        selector = InitialTpSelector(
            optical, images, labels, trial,
            min_dist=options["min_dist"],
            mismatch_seed_offset=options["mismatch_seed_offset"],
            batch_size=batch_size,
            optimized_columns=None if optimized is None else optimized["columns"],
        )
        speckle_logged = False
        for count in options["pixel_counts"]:
            for method in options["methods"]:
                if run_key(method, count, trial.index) in done:
                    continue
                selection = selector.select(method, count)
                # H5 の「学習前」は、学習の出発点であるその試行の初期TPでの点数。
                initial_scores = selector.scores(trial.phase_seed).numpy()
                if not speckle_logged:
                    print(f"[SELECT] 試行{trial.index}: 初期TPシード {trial.phase_seed}  "
                          f"スペックルの大きさ（自己相関の半値全幅）"
                          f"{selector.speckle(trial.phase_seed):.2f}px")
                    speckle_logged = True

                directory = selection_dir(results_dir, trial.index, method, count)
                directory.mkdir(parents=True, exist_ok=True)
                columns = [int(c) for c in selection.columns]
                (directory / "columns.json").write_text(json.dumps({
                    "method": method,
                    "input_pixels": count,
                    "trial_index": trial.index,
                    "columns_in_selection_order": columns,
                    "selection_phase_seed": selection.selection_phase_seed,
                    "training_phase_seed": trial.phase_seed,
                    "min_dist": (options["min_dist"]
                                 if method in ("fisher_dist", "fisher_pair", "fisher_mismatch")
                                 else None),
                    "speckle_px": selection.speckle_px,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                np.save(directory / "scores_initial.npy", initial_scores.astype(np.float32))
                if (selection.scores is not None
                        and selection.selection_phase_seed != trial.phase_seed):
                    np.save(directory / "scores_selection.npy",
                            selection.scores.numpy().astype(np.float32))

                result = evaluator.evaluate_trial(
                    columns, trial, with_test=True,
                    track_validation=options["track_validation"], keep_final_phase=True,
                )
                final_features = capture_feature_pool(
                    optical, images, result.final_phase, batch_size)
                final_scores = fisher_scores(final_features, labels).numpy()
                np.save(directory / "scores_final.npy", final_scores.astype(np.float32))

                append_jsonl(results_dir / "runs.jsonl", {
                    "method": method,
                    "input_pixels": count,
                    "trial_index": trial.index,
                    "phase_seed": trial.phase_seed,
                    "training_seed": trial.training_seed,
                    "pixel_seed": trial.pixel_seed,
                    "selection_phase_seed": selection.selection_phase_seed,
                    "validation_accuracy": result.validation_accuracy,
                    "test_accuracy": result.test_accuracy,
                    "validation_class_accuracies": list(result.validation_class_accuracies),
                    "test_class_accuracies": list(result.test_class_accuracies),
                    "validation_curve": (None if result.validation_curve is None
                                         else list(result.validation_curve)),
                    "train_curve": (None if result.train_curve is None
                                    else list(result.train_curve)),
                    "cluster_partition_id": result.cluster_partition_id,
                    "columns": columns,
                    "speckle_px": selection.speckle_px,
                    **score_metrics(columns, initial_scores, final_scores),
                    "seconds": round(result.seconds, 1),
                    "device": device_name(),
                    "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                })
                done.add(run_key(method, count, trial.index))
                print(f"[RUN] 試行{trial.index}  N={count}  {method}: "
                      f"検証={result.validation_accuracy * 100:.2f}%  "
                      f"テスト={result.test_accuracy * 100:.2f}%  "
                      f"time={result.seconds:.0f}s{evaluator.progress_note()}")


# ============================================================
# 集計
# ============================================================

def epochs_to_target(curve, target=TARGET_ACCURACY):
    """検証精度が初めて ``target`` 以上になったエポック（届かなければエポック数 + 1）。"""
    for epoch, value in enumerate(curve, start=1):
        if value >= target:
            return epoch
    return len(curve) + 1


def sign_test_p(wins, losses):
    """符号検定の両側 p 値（引き分けは除く）。"""
    n = wins + losses
    if n == 0:
        return float("nan")
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_difference(values):
    """対応のある差の集計（平均・標準偏差・標準誤差・t分布の信頼区間・勝ち数）。"""
    stats = describe(values)
    low = high = None
    if stats.se is not None:
        from scipy.stats import t
        half = t.ppf(0.5 + CONFIDENCE / 2, stats.n - 1) * stats.se
        low, high = stats.mean - half, stats.mean + half
    wins = sum(v > 0 for v in values)
    losses = sum(v < 0 for v in values)
    return {"stats": stats, "low": low, "high": high, "wins": wins, "losses": losses,
            "sign_p": sign_test_p(wins, losses)}


def by_key(records):
    """``(方式, 画素数, 試行)`` → 記録。同じ組が複数あれば最初のものを使う。"""
    table = {}
    for record in records:
        table.setdefault(run_key(record["method"], record["input_pixels"],
                                 record["trial_index"]), record)
    return table


def metric_value(record, metric):
    """記録から指標を取り出す。精度は%、エポックはそのまま。"""
    if metric == "validation":
        return record["validation_accuracy"] * 100
    if metric == "test":
        return record["test_accuracy"] * 100
    curve = record.get("validation_curve")
    if curve is None:
        return None
    if metric == "epochs_to_target":
        return epochs_to_target(curve)
    if metric == "curve_mean":
        return float(np.mean(curve)) * 100
    raise ValueError(metric)


METRIC_LABELS = {
    "validation": ("最終の検証精度", "ポイント"),
    "test": ("最終のテスト精度（記録のみ）", "ポイント"),
    "epochs_to_target": (f"検証精度が{TARGET_ACCURACY * 100:.0f}%に届いたエポック", "エポック"),
    "curve_mean": ("エポックごとの検証精度の平均（曲線の下の面積）", "ポイント"),
}


def comparisons(methods):
    """出す差の組 ``(方式A, 方式B)``（A − B）。"""
    pairs = [(m, BASELINE) for m in methods if m != BASELINE and BASELINE in methods]
    if "fisher_dist" in methods and "fisher_mismatch" in methods:
        pairs.append(("fisher_dist", "fisher_mismatch"))
    if "lda_greedy" in methods and "fisher_pair" in methods:
        pairs.append(("lda_greedy", "fisher_pair"))
    return pairs


def difference_rows(records, options):
    """全画素数・全比較組・全指標の、対応のある差。"""
    table = by_key(records)
    rows = []
    metrics = ["validation", "test"]
    if options["track_validation"]:
        metrics += ["epochs_to_target", "curve_mean"]
    for count in options["pixel_counts"]:
        for a, b in comparisons(options["methods"]):
            for metric in metrics:
                values = []
                for trial in options["trial_indices"]:
                    ra = table.get(run_key(a, count, trial))
                    rb = table.get(run_key(b, count, trial))
                    if ra and rb:
                        va, vb = metric_value(ra, metric), metric_value(rb, metric)
                        if va is not None and vb is not None:
                            values.append(va - vb)
                if values:
                    rows.append({"count": count, "a": a, "b": b, "metric": metric,
                                 **paired_difference(values)})
    return rows


def _r3(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), 3)


def _stats_line(stats, unit="%"):
    text = f"{stats.n}回  平均 {stats.mean:.2f}{unit}"
    if stats.sd is not None:
        text += f"  標準偏差 {stats.sd:.2f}  標準誤差 {stats.se:.2f}"
    return text + f"  最低 {stats.min:.2f}  最高 {stats.max:.2f}"


def series_label(method, count, counts):
    return method if len(counts) == 1 else f"{method}(N={count})"


def write_reports(results_dir, options):
    """``summary.csv``・``summary.txt``・``excel/`` を書く。"""
    records = read_jsonl(results_dir / "runs.jsonl")
    if not records:
        print("[SUMMARY] 記録がまだありません")
        return
    methods, counts = options["methods"], options["pixel_counts"]
    trials = options["trial_indices"]
    table = by_key(records)

    def group(method, count):
        return [table[k] for t in trials if (k := run_key(method, count, t)) in table]

    # --- summary.csv（1回の学習ごとに1行） ---
    fieldnames = [
        "method", "input_pixels", "trial_index", "validation_accuracy", "test_accuracy",
        "epochs_to_target", "validation_curve_mean",
        "selected_initial_mean", "selected_final_mean", "selected_ratio_initial",
        "selected_ratio_final", "spearman_initial_final", "top_overlap", "speckle_px",
        "phase_seed", "training_seed", "pixel_seed", "selection_phase_seed",
        "cluster_partition_id", "seconds", "device",
    ] + [f"test_class_{i}_accuracy" for i in range(config.NUM_CLASSES)]
    csv_path = results_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for record in sorted(table.values(), key=lambda r: (r["input_pixels"],
                                                            r["trial_index"],
                                                            methods.index(r["method"])
                                                            if r["method"] in methods else 99)):
            row = dict(record)
            row["validation_accuracy"] = record["validation_accuracy"] * 100
            row["test_accuracy"] = record["test_accuracy"] * 100
            row["epochs_to_target"] = metric_value(record, "epochs_to_target")
            row["validation_curve_mean"] = metric_value(record, "curve_mean")
            for i, value in enumerate(record["test_class_accuracies"]):
                row[f"test_class_{i}_accuracy"] = value * 100
            writer.writerow(row)
    print(f"[SAVE] {csv_path}")

    differences = difference_rows(records, options)

    # --- summary.txt ---
    lines = [
        "初期TPで選んだ入力ピクセルとランダム座標の比較", "=" * 44, "",
        f"環境: {config.MODE}  デバイス: {records[0].get('device')}",
        f"方式: {', '.join(methods)}",
        f"画素数: {', '.join(map(str, counts))}",
        f"試行: {trials[0]}〜{trials[-1]}（{len(trials)}回）" if trials == list(
            range(trials[0], trials[-1] + 1)) else f"試行: {trials}",
        f"間隔: {options['min_dist']}px  選ぶのに使った画像: "
        f"{options['selection_images_per_class']}枚/クラス  "
        f"fisher_mismatch のシードのずれ: {options['mismatch_seed_offset']}",
        "判断は検証精度で行い、テスト精度は記録だけ。",
        f"差の信頼区間は t 分布の{CONFIDENCE * 100:.0f}%。",
    ]
    speckles = [r["speckle_px"] for r in records if r.get("speckle_px") is not None]
    if speckles:
        s = describe(speckles)
        lines.append(f"スペックルの大きさ（初期TPの強度の自己相関の半値全幅）: 平均 {s.mean:.2f}px"
                     f"（{s.min:.2f}〜{s.max:.2f}）")
    for count in counts:
        lines += ["", f"■ {count}画素", "-" * 20]
        for method in methods:
            runs = group(method, count)
            if not runs:
                lines.append(f"{method}: 記録なし")
                continue
            validation = describe(r["validation_accuracy"] * 100 for r in runs)
            test = describe(r["test_accuracy"] * 100 for r in runs)
            passed = sum(r["validation_accuracy"] >= TARGET_ACCURACY for r in runs)
            lines.append(f"{method}:")
            lines.append(f"  検証 {_stats_line(validation)}  "
                         f"{TARGET_ACCURACY * 100:.0f}%以上 {passed}/{len(runs)}")
            lines.append(f"  テスト {_stats_line(test)}")
            if options["track_validation"]:
                reach = describe(metric_value(r, "epochs_to_target") for r in runs)
                lines.append(f"  {TARGET_ACCURACY * 100:.0f}%に届いたエポック 平均 {reach.mean:.2f}"
                             f"（届かなければ {len(runs[0]['validation_curve']) + 1} として計算）")
            classes = "  ".join(
                f"{i}: {describe(r['test_class_accuracies'][i] * 100 for r in runs).mean:.2f}%"
                for i in range(config.NUM_CLASSES))
            lines.append(f"  クラス別テスト精度 {classes}")
            h5 = {key: describe(r[key] for r in runs).mean for key in (
                "selected_initial_mean", "selected_final_mean", "selected_ratio_initial",
                "selected_ratio_final", "spearman_initial_final", "top_overlap")}
            lines.append(
                f"  F(p)（選んだ画素の平均）学習前 {h5['selected_initial_mean']:.4g} → "
                f"学習後 {h5['selected_final_mean']:.4g}  "
                f"全画素比 {h5['selected_ratio_initial']:.2f} → {h5['selected_ratio_final']:.2f}  "
                f"順位相関 {h5['spearman_initial_final']:.3f}  "
                f"上位{count}画素の重なり {h5['top_overlap']:.1f}")
        rows = [d for d in differences if d["count"] == count]
        if rows:
            lines += ["", "対応のある差（同じ試行どうし）"]
        for d in rows:
            label, unit = METRIC_LABELS[d["metric"]]
            s = d["stats"]
            text = f"  {d['a']} − {d['b']}  {label}: 平均 {s.mean:+.3f} {unit}"
            if s.se is not None:
                text += (f"  標準誤差 {s.se:.3f}  {CONFIDENCE * 100:.0f}%信頼区間 "
                         f"[{d['low']:+.3f}, {d['high']:+.3f}]")
            text += (f"  上回った {d['wins']}/{s.n}  下回った {d['losses']}/{s.n}  "
                     f"符号検定 p={d['sign_p']:.3g}")
            lines.append(text)

    count_rows = []
    if len(counts) > 1:
        lines += ["", f"■ 全試行が検証{TARGET_ACCURACY * 100:.0f}%以上になる最小の画素数（段階1と同じ判定）"]
        for method in methods:
            method_records = [r for r in table.values() if r["method"] == method]
            if not method_records:
                continue
            summaries = summarize_counts(method_records, trials)
            status, selected, blocked_by, candidate = select_pixel_count(
                summaries, TARGET_ACCURACY, counts)
            if selected is not None:
                text = f"{selected}画素"
            elif blocked_by is not None:
                text = f"決められない（{blocked_by}画素が未完了。候補 {candidate}）"
            else:
                text = "なし（最大の画素数でも届かない）"
            lines.append(f"  {method}: {text}")
            for summary in summaries:
                count_rows.append((summary.input_pixels, method, summary, status))

    text_path = results_dir / "summary.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {text_path}")
    print()
    print("\n".join(lines))

    # --- excel/ ---
    excel_dir = results_dir / EXCEL_DIR_NAME
    summary_rows = []
    for count in counts:
        for method in methods:
            runs = group(method, count)
            if not runs:
                continue
            v = describe(r["validation_accuracy"] * 100 for r in runs)
            t = describe(r["test_accuracy"] * 100 for r in runs)
            reach = (describe(metric_value(r, "epochs_to_target") for r in runs).mean
                     if options["track_validation"] else None)
            summary_rows.append([count, method, v.n, _r3(v.mean), _r3(v.sd), _r3(v.se),
                                 _r3(v.min), _r3(t.mean), _r3(t.sd), _r3(t.se), _r3(reach)])
    write_excel_csv(
        excel_dir / "selection_summary.csv",
        ["画素数", "方式", "回数", "検証精度_平均[%]", "検証精度_標準偏差[%]",
         "検証精度_標準誤差[%]", "検証精度_最低[%]", "テスト精度_平均[%]",
         "テスト精度_標準偏差[%]", "テスト精度_標準誤差[%]",
         f"{TARGET_ACCURACY * 100:.0f}%到達エポック_平均"],
        summary_rows,
    )

    trial_header = ["画素数", "試行"]
    for method in methods:
        trial_header += [f"{method}_検証[%]", f"{method}_テスト[%]"]
    trial_rows = []
    for count in counts:
        for trial in trials:
            row = [count, trial]
            for method in methods:
                record = table.get(run_key(method, count, trial))
                row += ([_r3(record["validation_accuracy"] * 100),
                         _r3(record["test_accuracy"] * 100)] if record else [None, None])
            trial_rows.append(row)
    write_excel_csv(excel_dir / "selection_trials.csv", trial_header, trial_rows)

    write_excel_csv(
        excel_dir / "selection_difference.csv",
        ["画素数", "比較", "指標", "単位", "回数", "差の平均", "差の標準偏差", "差の標準誤差",
         f"{CONFIDENCE * 100:.0f}%信頼区間_下限", f"{CONFIDENCE * 100:.0f}%信頼区間_上限",
         "上回った試行数", "下回った試行数", "符号検定p値"],
        [[d["count"], f"{d['a']}−{d['b']}", METRIC_LABELS[d["metric"]][0],
          METRIC_LABELS[d["metric"]][1], d["stats"].n, _r3(d["stats"].mean),
          _r3(d["stats"].sd), _r3(d["stats"].se), _r3(d["low"]), _r3(d["high"]),
          d["wins"], d["losses"], _r3(d["sign_p"])] for d in differences],
    )

    if options["track_validation"]:
        curve_header = ["エポック"]
        curve_columns = []
        for count in counts:
            for method in methods:
                runs = [r for r in group(method, count) if r.get("validation_curve")]
                if runs:
                    label = series_label(method, count, counts)
                    curve_header += [f"{label}_平均[%]", f"{label}_標準誤差[%]"]
                    curve_columns.append(runs)
        n_epochs = max((len(r["validation_curve"]) for runs in curve_columns for r in runs),
                       default=0)
        curve_rows = []
        for epoch in range(n_epochs):
            row = [epoch + 1]
            for runs in curve_columns:
                values = [r["validation_curve"][epoch] * 100 for r in runs
                          if len(r["validation_curve"]) > epoch]
                s = describe(values) if values else None
                row += [_r3(s.mean), _r3(s.se)] if s else [None, None]
            curve_rows.append(row)
        write_excel_csv(excel_dir / "selection_curves.csv", curve_header, curve_rows)

    class_header = ["クラス"]
    class_groups = []
    for count in counts:
        for method in methods:
            runs = group(method, count)
            if runs:
                label = series_label(method, count, counts)
                class_header += [f"{label}_平均[%]", f"{label}_標準偏差[%]",
                                 f"{label}_標準誤差[%]"]
                class_groups.append(runs)
    class_rows = []
    for class_id in range(config.NUM_CLASSES):
        row = [class_id]
        for runs in class_groups:
            s = describe(r["test_class_accuracies"][class_id] * 100 for r in runs)
            row += [_r3(s.mean), _r3(s.sd), _r3(s.se)]
        class_rows.append(row)
    write_excel_csv(excel_dir / "selection_class.csv", class_header, class_rows)

    score_rows = []
    for count in counts:
        for method in methods:
            runs = group(method, count)
            if not runs:
                continue
            row = [count, method, len(runs)]
            for key in ("selected_initial_mean", "selected_final_mean",
                        "selected_ratio_initial", "selected_ratio_final",
                        "spearman_initial_final", "top_overlap"):
                s = describe(r[key] for r in runs)
                row += [f"{s.mean:.6g}", None if s.se is None else f"{s.se:.6g}"]
            score_rows.append(row)
    write_excel_csv(
        excel_dir / "selection_scores.csv",
        ["画素数", "方式", "回数",
         "選んだ画素のF_学習前_平均", "選んだ画素のF_学習前_標準誤差",
         "選んだ画素のF_学習後_平均", "選んだ画素のF_学習後_標準誤差",
         "全画素比_学習前_平均", "全画素比_学習前_標準誤差",
         "全画素比_学習後_平均", "全画素比_学習後_標準誤差",
         "順位相関(学習前,学習後)_平均", "順位相関_標準誤差",
         "上位N画素の重なり_平均", "上位N画素の重なり_標準誤差"],
        score_rows,
    )

    entries = [
        ("selection_summary.csv", "画素数・方式ごとの検証・テスト精度の集計",
         "集合縦棒グラフ＋標準誤差の誤差範囲"),
        ("selection_trials.csv", "試行ごとの各方式の検証・テスト精度",
         "散布図で方式を並べる"),
        ("selection_difference.csv", "同じ試行どうしの差（方式 − random など）と信頼区間",
         "表として使う。縦棒グラフ＋信頼区間でもよい"),
        ("selection_class.csv", "クラスごとのテスト精度", "集合縦棒グラフ＋標準誤差の誤差範囲"),
        ("selection_scores.csv", "学習前後の F(p) の指標（H5）", "表として使う"),
    ]
    if options["track_validation"]:
        entries.insert(3, ("selection_curves.csv", "エポックごとの検証精度（方式ごとの平均・標準誤差）",
                           "折れ線グラフ＋標準誤差の誤差範囲"))
    if len(counts) > 1:
        write_excel_csv(
            excel_dir / "selection_count_curve.csv",
            ["画素数", "方式", "回数", "検証精度_平均[%]", "検証精度_最低[%]",
             "検証精度_標準誤差[%]", "合格(1/0)"],
            [[count, method, s.validation.n, _r3(s.validation.mean * 100),
              _r3(s.validation.min * 100),
              None if s.validation.se is None else _r3(s.validation.se * 100),
              status.get(count) == PASSED]
             for count, method, s, status in count_rows],
        )
        entries.append(("selection_count_curve.csv",
                        f"画素数ごとの検証精度と、全試行{TARGET_ACCURACY * 100:.0f}%以上の合否",
                        "散布図（直線）。方式ごとに系列を分ける"))
    write_excel_readme(excel_dir, entries)


# ============================================================
# 入口
# ============================================================

def main(args, results_dir):
    if config.MODE != "sim":
        raise RuntimeError("この比較はsimモード専用です。config.MODE を 'sim' にしてください")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    check_trial_groups()

    joint_settings = JointTpSettings.from_config()
    resume = args.resume is not None
    if resume:
        options = load_settings(results_dir)["options"]
    else:
        options = options_from_args(args)
    trials = make_trials(options["trial_indices"])
    counts = options["pixel_counts"]
    if max(counts) > config.CCD_SIZE ** 2 or min(counts) < 1:
        raise ValueError(f"画素数は1〜{config.CCD_SIZE ** 2}にしてください: {counts}")
    if options["selection_images_per_class"] < 2:
        raise ValueError("選ぶのに使う画像は1クラス2枚以上にしてください")

    conditions = learning_conditions(joint_settings)
    prepare_settings(results_dir, {
        "stage": "pixel_selection_comparison",
        "options": options,
        "trials": trial_table(trials),
        **conditions,
    }, resume)

    runs_path = results_dir / "runs.jsonl"
    done = len(by_key(read_jsonl(runs_path)))
    planned = len(counts) * len(options["methods"]) * len(trials)
    print(f"[SETUP] 結果: {results_dir}")
    print(f"[SETUP] 方式 {options['methods']}  画素数 {counts}")
    print(f"[SETUP] 試行 {len(trials)}回（{options['trial_indices']}）  学習 {planned}回"
          f"（済み {done}回）  デバイス {config.DEVICE}  スレッド {torch.get_num_threads()}")
    print(f"[SETUP] 間隔 {options['min_dist']}px  選ぶのに使う画像 "
          f"{options['selection_images_per_class']}枚/クラス  "
          f"エポックごとの検証 {'あり' if options['track_validation'] else 'なし'}")
    print_reproduction_block(
        r"uv run python c-SPSA\scripts\compare_pixel_selection.py "
        f"--resume {results_dir}",
        {"options": options,
         "TRIAL_PHASE_SEED_BASE": config.TRIAL_PHASE_SEED_BASE,
         "TRIAL_TRAINING_SEED_BASE": config.TRIAL_TRAINING_SEED_BASE,
         "TRIAL_PIXEL_SEED_BASE": config.TRIAL_PIXEL_SEED_BASE,
         **conditions},
        notes=["全条件は settings.json にも保存しています"],
    )

    print("\n[DATA] MNISTを読み込んでいます...")
    train_dataset, test_dataset = load_mnist()
    search_index_map, validation_images, validation_labels, test_images, test_labels = (
        split_search_data(train_dataset, test_dataset, joint_settings)
    )
    images, labels = selection_images(
        train_dataset, search_index_map, options["selection_images_per_class"])
    print(f"[DATA] 選ぶのに使う画像: 学習の母集団の各クラス先頭 "
          f"{options['selection_images_per_class']}枚（計{len(labels)}枚、検証・テストは使わない）")

    optical = OpticalSystem()
    try:
        evaluator = JointTpEvaluator(
            optical, train_dataset, search_index_map,
            validation_images, validation_labels, test_images, test_labels,
            tuple(config.CLASSIFIER_HIDDEN_DIMS), float(config.CLASSIFIER_DROPOUT),
            joint_settings, planned_evaluations=planned - done,
        )
        print(f"[SETUP] 評価方法: {evaluator.describe()}")
        run_comparison(evaluator, optical, images, labels, trials, options, results_dir)
    finally:
        optical.close()

    write_reports(results_dir, options)


if __name__ == "__main__":
    arguments = parse_args()
    directory = arguments.resume.resolve() if arguments.resume else new_results_dir(
        "pixel_selection_comparison")
    raise SystemExit(run_with_log(
        lambda: main(arguments, directory),
        directory / "execution_log.txt",
        append=arguments.resume is not None,
    ))
