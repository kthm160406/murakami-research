"""最適化CCD座標とランダム座標を、同条件で繰り返し比較する。

座標の最適化（``search_pixel_coordinates.py`` など）が推奨した座標が本当に効くのかを
確かめる検証用。1回の実行で「最適化座標」と「ランダム座標」の学習・推論を
試行ごとに交互に行い、全試行の結果を1つの表にまとめる。sim と real のどちらでも動く。

比較の設計
----------
試行 i（``config.COMPARISON_TRIALS``）では、両条件で次を揃える。

* **初期TP** — 試行ごとに変える。両条件で同じなので、クラスタ分割も同じになる
* **学習の乱数** — MLP初期化・バッチ順序・SPSA摂動符号
* **入力ピクセル数・MLP構成・学習条件・テストデータ**

違うのはCCD座標だけ:

* **最適化座標** — 毎回まったく同じ座標
* **ランダム座標** — 試行ごとに別の座標を引く。座標の引き運も含めたベースラインになる

比較に使う試行は、最適化に使った試行と重ならないようにしてある
（:func:`~modules_basic.trials.check_trial_groups`）。

出力
----
``c-SPSA/results/coordinate_comparison_.../`` の下に、試行ごとの結果ディレクトリ
（``optimized_01`` … / ``random_01`` …）、全試行の ``summary.csv``、集計の
``summary.txt``、Excelでグラフにしやすい ``excel/`` を作る。

1回の学習が終わるたびに ``runs.jsonl`` へ記録するので、実機で何日もかかる比較が
途中で止まっても ``--resume <結果ディレクトリ>`` で続きから再開できる。
学習の途中経過も各試行のディレクトリの ``training_checkpoint.pt`` へエポックごとに
保存するので、1回の学習の途中で止まっても、失うのは最大1エポック分で済む。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from modules_basic import config
from modules_basic.datasets import indices_by_class, load_mnist, make_subset
from modules_basic.execution_log import print_reproduction_block, run_with_log
from modules_basic.experiment import run_training_experiment
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result
from modules_basic.pixel_optimization import seed_everything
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

#: 座標の最適化（段階2）と比較で一致しているべき学習条件。
_SHARED_CONDITIONS = (
    "tm", "slm_size", "ccd_size", "num_classes", "num_clusters", "cluster_kmeans_seed",
    "epochs", "train_size_per_class", "batch_size", "classifier_hidden_dims",
    "classifier_dropout", "classifier_lr", "spsa",
)

#: 条件の識別子と表示名。ディレクトリ名の接頭辞にもなる。
CONDITIONS = (("optimized", "最適化座標"), ("random", "ランダム座標"))

#: 各試行のディレクトリに置く、学習の途中経過のファイル名。
CHECKPOINT_NAME = "training_checkpoint.pt"


def parse_args(argv=None):
    """最適化結果と繰り返し回数を受け取る。"""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pixel_optimization_results", type=Path,
                        help="座標の最適化の結果ディレクトリ")
    parser.add_argument("--mode", choices=("sim", "real"),
                        help="光学系モード。省略時はconfig.MODEを使用")
    parser.add_argument("--repeats", type=int,
                        help="各条件の回数。省略時は config.COMPARISON_TRIALS の全試行")
    parser.add_argument("--resume", type=Path, help="途中で止まった比較の結果ディレクトリ")
    return parser.parse_args(argv)


def create_comparison_dir():
    """今回の比較専用resultsディレクトリを新規作成する。"""
    return new_results_dir("coordinate_comparison")


def apply_condition(condition, repeat, trial, recommendation, comparison_dir):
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
        config.PIXEL_SELECTION_SEED = trial.pixel_seed

    # 学習の乱数は試行だけで決まる。条件が変わっても同じ値になるので、
    # 最適化座標とランダム座標が同じ初期MLP・同じバッチ順序から出発する。
    seed_everything(trial.training_seed)

    results_dir = comparison_dir / f"{condition}_{repeat:02d}"
    config.RESULTS_DIR = results_dir
    config.RUN_NAME = results_dir.name
    return results_dir


def warn_if_search_conditions_differ(results_dir, conditions):
    """座標を最適化したときの学習条件と、今の比較の学習条件が違えば警告する。"""
    if not (Path(results_dir) / "settings.json").exists():
        return
    search = load_settings(results_dir)
    keys = [key for key in _SHARED_CONDITIONS if key != "tm" or config.MODE == "sim"]
    differences = [key for key in keys if key in search and search[key] != conditions[key]]
    if differences:
        print("[WARN] 座標を最適化したときと学習条件が違います: "
              + ", ".join(f"{key}（最適化 {search[key]} / 今 {conditions[key]}）"
                          for key in differences))


def summarize(records):
    """条件ごとのテスト精度[%]を集計する。"""
    return {
        condition: describe(r["test_accuracy"] for r in records if r["condition"] == condition)
        for condition, _ in CONDITIONS
        if any(r["condition"] == condition for r in records)
    }


def paired_rows(records):
    """試行ごとの（最適化, ランダム, 差）。両条件が揃った試行だけ。"""
    by_key = {(r["condition"], r["repeat"]): r for r in records}
    rows = []
    for repeat in sorted({r["repeat"] for r in records}):
        optimized = by_key.get(("optimized", repeat))
        random_run = by_key.get(("random", repeat))
        if optimized and random_run:
            rows.append((repeat, optimized, random_run))
    return rows


def _stats_text(stats):
    text = f"{stats.n}回  平均 {stats.mean:.2f}"
    if stats.sd is not None:
        text += f"  標準偏差 {stats.sd:.2f}  標準誤差 {stats.se:.2f}"
    return text


def _r3(value):
    return None if value is None else round(value, 3)


def write_summary(comparison_dir, records):
    """全試行のCSV、集計テキスト、Excel用CSVを保存する。"""
    csv_path = comparison_dir / "summary.csv"
    fieldnames = [
        "condition", "repeat", "trial_index", "run_name", "test_accuracy",
        "best_train_accuracy", "input_pixels", "cluster_partition_id",
        "initial_phase_seed", "training_seed", "pixel_selection_seed", "elapsed_seconds",
        "resumed_from_epoch",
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

    summary = summarize(records)
    pairs = paired_rows(records)
    differences = [o["test_accuracy"] - r["test_accuracy"] for _, o, r in pairs]
    wins = sum(value > 0 for value in differences)
    lines = [
        "CCD座標の比較結果", "================", "",
        f"環境: {config.MODE}",
        f"最適化結果: {records[0]['optimization_results']}",
        f"入力ピクセル数: {records[0]['input_pixels']}",
        f"試行: {', '.join(str(i) for i in sorted({r['trial_index'] for r in records}))}",
        "", "テスト精度 [%]", "--------------",
    ]
    for condition, label in CONDITIONS:
        if condition in summary:
            stats = summary[condition]
            lines.append(f"{label}: {_stats_text(stats)}  最小 {stats.min:.2f}  "
                         f"最大 {stats.max:.2f}")
    if differences:
        lines += [
            "", "対応のある差（同じ試行どうし、最適化 − ランダム）",
            "--------------------------------------------------",
            f"{_stats_text(describe(differences))} ポイント  "
            f"最適化座標が上回った試行 {wins}/{len(differences)}",
        ]
    lines += ["", "各試行", "------"]
    for record in records:
        line = (
            f"{record['run_name']}: テスト {record['test_accuracy']:.2f}%  "
            f"訓練ベスト {record['best_train_accuracy']:.2f}%  試行 {record['trial_index']}  "
            f"初期TPシード {record['initial_phase_seed']}  "
            f"学習シード {record['training_seed']}  座標シード {record['pixel_selection_seed']}"
        )
        if record.get("resumed_from_epoch") is not None:
            line += f"  （{record['resumed_from_epoch']}エポック済みの途中経過から再開）"
        lines.append(line)
    text_path = comparison_dir / "summary.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {text_path}")
    print()
    print("\n".join(lines))

    excel_dir = comparison_dir / EXCEL_DIR_NAME
    write_excel_csv(
        excel_dir / "comparison_summary.csv",
        ["環境", "条件", "回数", "テスト精度_平均[%]", "標準偏差[%]", "標準誤差[%]",
         "最小[%]", "最大[%]"],
        [[config.MODE, label, s.n, _r3(s.mean), _r3(s.sd), _r3(s.se), _r3(s.min), _r3(s.max)]
         for condition, label in CONDITIONS if (s := summary.get(condition))],
    )
    write_excel_csv(
        excel_dir / "comparison_trials.csv",
        ["試行", "最適化座標[%]", "ランダム座標[%]", "差(最適化−ランダム)[ポイント]"],
        [[o["trial_index"], _r3(o["test_accuracy"]), _r3(r["test_accuracy"]),
          _r3(o["test_accuracy"] - r["test_accuracy"])] for _, o, r in pairs],
    )
    if differences:
        diff = describe(differences)
        write_excel_csv(
            excel_dir / "comparison_difference.csv",
            ["環境", "回数", "差の平均[ポイント]", "差の標準偏差[ポイント]",
             "差の標準誤差[ポイント]", "最適化座標が上回った試行数"],
            [[config.MODE, diff.n, _r3(diff.mean), _r3(diff.sd), _r3(diff.se), wins]],
        )
    class_header = ["クラス"]
    for _, label in CONDITIONS:
        class_header += [f"{label}_平均[%]", f"{label}_標準偏差[%]", f"{label}_標準誤差[%]"]
    class_rows = []
    for class_id in range(config.NUM_CLASSES):
        row = [class_id]
        for condition, _ in CONDITIONS:
            values = [r["class_accuracies"][class_id] for r in records
                      if r["condition"] == condition]
            stats = describe(values) if values else None
            row += [_r3(stats.mean), _r3(stats.sd), _r3(stats.se)] if stats else [None] * 3
        class_rows.append(row)
    write_excel_csv(excel_dir / "comparison_class.csv", class_header, class_rows)
    write_excel_readme(excel_dir, [
        ("comparison_summary.csv", "条件ごとのテスト精度（平均・標準偏差・標準誤差・最小・最大）",
         "縦棒グラフ＋標準誤差の誤差範囲。sim と real の行を1つの表に貼り合わせて並べられる"),
        ("comparison_trials.csv", "試行ごとの両条件のテスト精度と差",
         "散布図（直線）で2条件を並べる。差は縦棒グラフ"),
        ("comparison_difference.csv", "同じ試行どうしの差の平均・標準偏差・標準誤差",
         "表として使う"),
        ("comparison_class.csv", "クラスごとのテスト精度（条件ごとの平均・標準偏差・標準誤差）",
         "集合縦棒グラフ＋標準誤差の誤差範囲"),
    ])


def main(args, comparison_dir):
    """両条件を交互に実行し、結果をまとめる。"""
    if args.mode is not None:
        config.MODE = args.mode
    check_trial_groups()
    trials = make_trials(config.COMPARISON_TRIALS)
    if args.repeats is not None:
        if not 1 <= args.repeats <= len(trials):
            raise ValueError(f"--repeats は1〜{len(trials)}にしてください")
        trials = trials[:args.repeats]

    recommendation = load_pixel_optimization_result(args.pixel_optimization_results)
    conditions = learning_conditions()
    resume = getattr(args, "resume", None) is not None
    prepare_settings(comparison_dir, {
        "stage": "comparison",
        "optimization_results": str(recommendation.results_dir),
        "input_pixels": recommendation.input_pixels,
        "pixel_indices": list(recommendation.pixel_indices),
        "trials": trial_table(trials),
        **conditions,
    }, resume)
    warn_if_search_conditions_differ(recommendation.results_dir, conditions)
    runs_path = comparison_dir / "runs.jsonl"
    records = read_jsonl(runs_path)
    done = {(record["condition"], record["repeat"]) for record in records}
    print(f"[SETUP] 最適化結果: {recommendation.results_dir}")
    print(f"[SETUP] 比較結果保存先: {comparison_dir}")
    print(f"[SETUP] 入力ピクセル数={recommendation.input_pixels}  試行 "
          f"{trials[0].index}〜{trials[-1].index}（{len(trials)}回） × {len(CONDITIONS)}条件")
    command = (r"uv run python c-SPSA\scripts\compare_pixel_coordinates.py "
               f"{args.pixel_optimization_results}")
    if args.mode is not None:
        command += f" --mode {args.mode}"
    if args.repeats is not None:
        command += f" --repeats {args.repeats}"
    command += f"  （再開: --resume {comparison_dir}）"
    print_reproduction_block(
        command,
        {
            "MODE": config.MODE,
            "EPOCHS": config.EPOCHS,
            "NUM_CLASSES": config.NUM_CLASSES,
            "NUM_CLUSTERS": config.NUM_CLUSTERS,
            "TRAIN_SIZE_PER_CLASS": config.TRAIN_SIZE_PER_CLASS,
            "TEST_SIZE_PER_CLASS": config.TEST_SIZE_PER_CLASS,
            "COMPARISON_TRIALS": tuple(trial.index for trial in trials),
            "TRIAL_PHASE_SEED_BASE": config.TRIAL_PHASE_SEED_BASE,
            "TRIAL_TRAINING_SEED_BASE": config.TRIAL_TRAINING_SEED_BASE,
            "TRIAL_PIXEL_SEED_BASE": config.TRIAL_PIXEL_SEED_BASE,
            "CLUSTER_KMEANS_SEED": config.CLUSTER_KMEANS_SEED,
            "MLP_INPUT_PIXELS": recommendation.input_pixels,
        },
        notes=[
            "TPとMLP: 両条件とも毎回初期化し、c-SPSAとAdamで学習（固定しない）",
            "初期TP・学習の乱数: 試行ごとに変え、同じ試行の2条件では同じ",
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
    try:
        total = len(trials) * len(CONDITIONS)
        count = 0
        for repeat, trial in enumerate(trials, start=1):
            for condition, label in CONDITIONS:
                count += 1
                if (condition, repeat) in done:
                    continue
                results_dir = apply_condition(
                    condition, repeat, trial, recommendation, comparison_dir)
                print(f"\n{'=' * 70}")
                print(f"[RUN] {count}/{total}  {label}  試行{trial.index}  -> {results_dir.name}")
                print(f"{'=' * 70}")
                result = run_training_experiment(
                    optical, train_dataset, train_index_map, test_images, test_labels,
                    initial_phase_seed=trial.phase_seed,
                    checkpoint_path=results_dir / CHECKPOINT_NAME)
                record = {
                    "condition": condition,
                    "repeat": repeat,
                    "trial_index": trial.index,
                    "run_name": results_dir.name,
                    "test_accuracy": result.test_accuracy,
                    "best_train_accuracy": result.best_train_accuracy,
                    "class_accuracies": result.class_accuracies,
                    "input_pixels": result.input_pixels,
                    "cluster_partition_id": result.cluster_partition_id,
                    "initial_phase_seed": result.initial_phase_seed,
                    "training_seed": trial.training_seed,
                    "pixel_selection_seed": config.PIXEL_SELECTION_SEED,
                    "elapsed_seconds": round(result.elapsed_seconds, 1),
                    "resumed_from_epoch": result.resumed_from_epoch,
                    "optimization_results": str(recommendation.results_dir),
                }
                append_jsonl(runs_path, record)
                records.append(record)
    finally:
        optical.close()

    # 同じ試行の2条件でクラスタ分割がずれていれば、比較の前提が崩れている。
    for repeat, optimized, random_run in paired_rows(records):
        if optimized["cluster_partition_id"] != random_run["cluster_partition_id"]:
            print(f"[WARN] 試行{optimized['trial_index']}の2条件でクラスタ分割IDが違います。"
                  "CLUSTER_KMEANS_SEED・NUM_CLUSTERSを確認してください")

    print(f"\n{'=' * 70}")
    write_summary(comparison_dir, records)


if __name__ == "__main__":
    arguments = parse_args()
    directory = (arguments.resume.resolve() if arguments.resume
                 else create_comparison_dir())
    raise SystemExit(run_with_log(lambda: main(arguments, directory),
                                  directory / "execution_log.txt",
                                  append=arguments.resume is not None))
