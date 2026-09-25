"""最適化CCD座標とランダム座標を、同条件で繰り返し比較する。

``optimize_pixels.py`` が推奨した座標が本当に効くのかを確かめる検証フェーズ用。
1回の実行で「最適化座標」と「ランダム座標」の学習・推論を指定回数ずつ行い、
全試行の結果を1つの表にまとめる。

比較の設計
----------
両条件で揃えるもの:

* **初期TP** — :data:`~modules_basic.config.INITIAL_PHASE_SEED` から生成する。
  全試行で同一なので、クラスタ分割も同一になる
* **入力ピクセル数** — 最適化ログの推奨値
* **MLP構成** — 隠れ層・Dropout・学習率
* **学習条件** — エポック数、訓練枚数、バッチサイズ、テストデータ
* **学習の乱数** — 試行 ``i`` では両条件に同じシードを与える。MLP初期化・
  バッチ順序・SPSA摂動符号が揃うため、対応のある比較になる

違うのはCCD座標だけ:

* **最適化座標** — 毎回まったく同じ座標。試行間の差は学習の確率性のみ
* **ランダム座標** — 試行ごとに別の座標を引く。座標の引き運も含めた
  ベースラインになる

TPとMLPはどちらの条件でも固定せず、毎回初期化してc-SPSAとAdamで学習する。
``optimize_pixels.py`` の内部評価とは独立した、本番と同じ条件での学習である。

出力
----
``c-SPSA/results/coordinate_comparison_.../`` の下に、試行ごとの結果ディレクトリ
（``optimized_01`` … / ``random_01`` …）と、全試行をまとめた ``summary.csv``、
集計を書いた ``summary.txt`` を作る。各試行のディレクトリの中身は
``basic_cspsa.py`` 1回分と同じ。
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from modules_basic import config
from modules_basic.datasets import indices_by_class, load_mnist, make_subset
from modules_basic.execution_log import print_reproduction_block, tee_console_output
from modules_basic.experiment import run_training_experiment
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result
from modules_basic.pixel_optimization import seed_everything

#: 条件の識別子と表示名。ディレクトリ名の接頭辞にもなる。
CONDITIONS = (("optimized", "最適化座標"), ("random", "ランダム座標"))


def parse_args():
    """最適化結果と繰り返し回数を受け取る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pixel_optimization_results",
        type=Path,
        help="optimize_pixels.py の結果ディレクトリ",
    )
    parser.add_argument(
        "--mode",
        choices=("sim", "real"),
        help="光学系モード。省略時はconfig.MODEを使用",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=10,
        help="各条件の繰り返し回数（既定10）",
    )
    parser.add_argument(
        "--training-seed-base",
        type=int,
        default=9000,
        help=(
            "試行iの学習シード。base+i を両条件へ同じように与え、"
            "対応のある比較にする（既定9000）"
        ),
    )
    parser.add_argument(
        "--random-pixel-seed-base",
        type=int,
        default=1000,
        help="ランダム座標を引くシード。試行iは base+i（既定1000）",
    )
    return parser.parse_args()


def create_comparison_dir():
    """今回の比較専用resultsディレクトリを新規作成する。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = config.RESULTS_ROOT / (
        f"coordinate_comparison_Nslm{config.SLM_SIZE}_Nccd{config.CCD_SIZE}_"
        f"{timestamp}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    return directory.resolve()


def apply_condition(condition, repeat, args, recommendation, comparison_dir):
    """1試行分のconfigを設定し、保存先を返す。

    座標以外の条件が試行間・条件間でずれないよう、ここで毎回すべて明示的に
    設定する。前の試行の設定が残っていると比較が壊れるため。
    """
    config.MLP_INPUT_PIXELS = recommendation.input_pixels
    if condition == "optimized":
        config.MLP_PIXEL_INDICES = recommendation.pixel_indices
        config.PIXEL_SELECTION_SEED = None  # 固定座標なので未使用
    else:
        config.MLP_PIXEL_INDICES = None
        config.PIXEL_SELECTION_SEED = args.random_pixel_seed_base + repeat

    # 学習の乱数は試行番号だけで決まる。条件が変わっても同じ値になるので、
    # 最適化座標とランダム座標が同じ初期MLP・同じバッチ順序から出発する。
    seed_everything(args.training_seed_base + repeat)

    results_dir = comparison_dir / f"{condition}_{repeat:02d}"
    config.RESULTS_DIR = results_dir
    config.RUN_NAME = results_dir.name
    return results_dir


def summarize(records):
    """条件ごとの平均・標準偏差などを計算する。"""
    summary = {}
    for condition, label in CONDITIONS:
        values = [r["test_accuracy"] for r in records if r["condition"] == condition]
        if not values:
            continue
        summary[condition] = {
            "label": label,
            "n": len(values),
            "mean": statistics.fmean(values),
            "min": min(values),
            "max": max(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    return summary


def paired_differences(records, repeats):
    """試行番号ごとの (最適化 − ランダム) の差を返す。

    両条件は同じ学習シードで走らせているため、試行番号で対応が付く。
    対応のある差を見ると、学習の確率性の影響を打ち消して座標の効果を見られる。
    """
    by_key = {(r["condition"], r["repeat"]): r["test_accuracy"] for r in records}
    differences = []
    for repeat in range(1, repeats + 1):
        optimized = by_key.get(("optimized", repeat))
        random_value = by_key.get(("random", repeat))
        if optimized is not None and random_value is not None:
            differences.append(optimized - random_value)
    return differences


def write_summary(comparison_dir, records, summary, differences):
    """CSVとテキストの集計を保存する。"""
    csv_path = comparison_dir / "summary.csv"
    fieldnames = [
        "condition", "repeat", "run_name", "test_accuracy", "best_train_accuracy",
        "input_pixels", "cluster_partition_id", "initial_phase_seed",
        "training_seed", "pixel_selection_seed", "elapsed_seconds",
    ] + [f"class_{i}_accuracy" for i in range(config.NUM_CLASSES)]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {key: record[key] for key in fieldnames if key in record}
            for index, value in enumerate(record["class_accuracies"]):
                row[f"class_{index}_accuracy"] = value
            writer.writerow(row)
    print(f"[SAVE] {csv_path}")

    lines = [
        "CCD座標の比較結果",
        "================",
        "",
        f"生成時刻: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"最適化結果: {records[0]['optimization_results']}",
        f"入力ピクセル数: {records[0]['input_pixels']}",
        f"初期TPシード: {records[0]['initial_phase_seed']}",
        f"クラスタ分割ID: {records[0]['cluster_partition_id']}",
        "",
        "テスト精度 [%]",
        "--------------",
    ]
    for condition, _ in CONDITIONS:
        item = summary.get(condition)
        if item is None:
            continue
        lines.append(
            f"{item['label']}: {item['n']}回  平均 {item['mean']:.2f}  "
            f"標準偏差 {item['stdev']:.2f}  最小 {item['min']:.2f}  "
            f"最大 {item['max']:.2f}"
        )
    if "optimized" in summary and "random" in summary:
        lines.append(
            f"平均の差（最適化 − ランダム）: "
            f"{summary['optimized']['mean'] - summary['random']['mean']:+.2f} ポイント"
        )
    if differences:
        wins = sum(1 for value in differences if value > 0)
        lines += [
            "",
            "対応のある差（同じ学習シードどうしの比較）",
            "------------------------------------------",
            f"平均 {statistics.fmean(differences):+.2f} ポイント  "
            + (f"標準偏差 {statistics.stdev(differences):.2f}  "
               if len(differences) > 1 else "")
            + f"最適化座標が勝った試行 {wins}/{len(differences)}",
        ]
    lines += [
        "",
        "各試行",
        "------",
    ]
    for record in records:
        lines.append(
            f"{record['run_name']}: テスト {record['test_accuracy']:.2f}%  "
            f"訓練ベスト {record['best_train_accuracy']:.2f}%  "
            f"学習シード {record['training_seed']}  "
            f"座標シード {record['pixel_selection_seed']}"
        )
    text_path = comparison_dir / "summary.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {text_path}")
    print()
    print("\n".join(lines))


def main(args, comparison_dir):
    """両条件を指定回数ずつ実行し、結果をまとめる。"""
    if args.mode is not None:
        config.MODE = args.mode
    if args.repeats < 1:
        raise ValueError("--repeats は1以上にしてください")
    if getattr(config, "INITIAL_PHASE_SEED", None) is None:
        raise ValueError(
            "INITIAL_PHASE_SEED を固定してください。None のままだと試行ごとに"
            "初期TPが変わり、最適化座標とランダム座標を同じ初期TPで比較できません"
        )

    recommendation = load_pixel_optimization_result(args.pixel_optimization_results)
    if recommendation.source_run is None:
        print("[SETUP] 最適化はTP非固定で実行されています（過去の学習結果に非依存）")
    print(f"[SETUP] 最適化結果: {recommendation.results_dir}")
    print(f"[SETUP] 比較結果保存先: {comparison_dir}")
    print(
        f"[SETUP] 入力ピクセル数={recommendation.input_pixels}  "
        f"繰り返し={args.repeats}回 × {len(CONDITIONS)}条件 = "
        f"{args.repeats * len(CONDITIONS)}回の学習"
    )
    print_reproduction_block(
        r"uv run python c-SPSA\scripts\compare_pixel_coordinates.py "
        f"{args.pixel_optimization_results} --repeats {args.repeats}",
        {
            "MODE": config.MODE,
            "EPOCHS": config.EPOCHS,
            "NUM_CLASSES": config.NUM_CLASSES,
            "NUM_CLUSTERS": config.NUM_CLUSTERS,
            "TRAIN_SIZE_PER_CLASS": config.TRAIN_SIZE_PER_CLASS,
            "TEST_SIZE_PER_CLASS": config.TEST_SIZE_PER_CLASS,
            "INITIAL_PHASE_SEED": config.INITIAL_PHASE_SEED,
            "CLUSTER_KMEANS_SEED": config.CLUSTER_KMEANS_SEED,
            "MLP_INPUT_PIXELS": recommendation.input_pixels,
        },
        notes=[
            "TP: 両条件とも毎回ランダム初期化し、c-SPSAで更新（固定しない）",
            "MLP: 両条件とも毎回ランダム初期化し、Adamで更新（固定しない）",
            "初期TP: INITIAL_PHASE_SEEDから生成するため全試行で同一",
            "違いはCCD座標だけ",
        ],
    )

    # 透過行列の読み込みとMNISTの走査は重いので、全試行で使い回す。
    print("\n[DATA] MNISTを読み込んでいます...")
    train_dataset, test_dataset = load_mnist()
    train_index_map = indices_by_class(train_dataset)
    test_index_map = indices_by_class(test_dataset)
    test_images, test_labels = make_subset(
        test_dataset, test_index_map, config.TEST_SIZE_PER_CLASS)
    print(f"[DATA] テストデータ: {len(test_labels)}枚")

    optical = OpticalSystem()
    records = []
    try:
        total = args.repeats * len(CONDITIONS)
        done = 0
        for repeat in range(1, args.repeats + 1):
            for condition, label in CONDITIONS:
                done += 1
                results_dir = apply_condition(
                    condition, repeat, args, recommendation, comparison_dir)
                print(f"\n{'=' * 70}")
                print(f"[RUN] {done}/{total}  {label}  試行{repeat}  -> {results_dir.name}")
                print(f"{'=' * 70}")
                result = run_training_experiment(
                    optical, train_dataset, train_index_map,
                    test_images, test_labels)
                records.append({
                    "condition": condition,
                    "repeat": repeat,
                    "run_name": results_dir.name,
                    "test_accuracy": result.test_accuracy,
                    "best_train_accuracy": result.best_train_accuracy,
                    "class_accuracies": result.class_accuracies,
                    "input_pixels": result.input_pixels,
                    "cluster_partition_id": result.cluster_partition_id,
                    "initial_phase_seed": result.initial_phase_seed,
                    "training_seed": args.training_seed_base + repeat,
                    "pixel_selection_seed": config.PIXEL_SELECTION_SEED,
                    "elapsed_seconds": round(result.elapsed_seconds, 1),
                    "optimization_results": str(recommendation.results_dir),
                })
    finally:
        optical.close()

    # クラスタ分割が試行間でずれていれば、比較の前提が崩れている。
    partition_ids = {record["cluster_partition_id"] for record in records}
    if len(partition_ids) > 1:
        print(
            f"[WARN] クラスタ分割IDが試行間で一致していません: {sorted(partition_ids)}。"
            "INITIAL_PHASE_SEED・CLUSTER_KMEANS_SEED・NUM_CLUSTERSを確認してください"
        )

    print(f"\n{'=' * 70}")
    write_summary(comparison_dir, records, summarize(records),
                  paired_differences(records, args.repeats))


def run_with_log(args):
    """比較全体の端末出力を1つのログへ同時保存する。"""
    comparison_dir = create_comparison_dir()
    log_path = comparison_dir / "execution_log.txt"
    exit_code = 0
    with tee_console_output(log_path) as resolved_log_path:
        started_at = datetime.now().astimezone()
        print(f"[LOG] 実行ログ: {resolved_log_path}")
        print(f"[LOG] 開始時刻: {started_at.isoformat(timespec='seconds')}")
        try:
            main(args, comparison_dir)
        except KeyboardInterrupt:
            exit_code = 130
            print("\n[ERROR] ユーザー操作により比較が中断されました", file=sys.stderr)
            traceback.print_exc()
        except BaseException:
            exit_code = 1
            print("\n[ERROR] 比較中に例外が発生しました", file=sys.stderr)
            traceback.print_exc()
        finally:
            finished_at = datetime.now().astimezone()
            elapsed = (finished_at - started_at).total_seconds()
            print(f"[LOG] 終了時刻: {finished_at.isoformat(timespec='seconds')}")
            print(f"[LOG] 実行時間: {elapsed:.1f}秒 / 終了コード: {exit_code}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_with_log(parse_args()))
