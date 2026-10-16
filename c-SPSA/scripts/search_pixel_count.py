"""段階1: 指定範囲のピクセル数をすべて学習する（simモード専用）。

各ピクセル数について ``config.PIXEL_COUNT_TRIALS`` の全試行（既定30回）で
TPとMLPを初期状態から学習し、検証精度とテスト精度を ``runs.jsonl`` に記録する。
要求精度はここでは使わない。全範囲が終わってから ``select_pixel_count.py`` で
結果をまとめ、要求精度を当てはめて最適なピクセル数を決める。

複数のPCで同時に進める場合は、範囲を分けてそれぞれのPCで実行する::

    PC1: uv run python c-SPSA\\scripts\\search_pixel_count.py --min 4 --max 60
    PC2: uv run python c-SPSA\\scripts\\search_pixel_count.py --min 68 --max 120

止まった場合は ``--resume <結果ディレクトリ>`` で続きから再開する。
範囲と学習条件は ``settings.json`` から読むので、範囲の指定は不要。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch

from modules_basic import config
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.execution_log import print_reproduction_block, run_with_log
from modules_basic.mask_evaluators import JointTpEvaluator, JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_count_search import pixel_counts, run_pixel_counts
from modules_basic.result_files import (
    learning_conditions,
    load_settings,
    new_results_dir,
    prepare_settings,
    read_jsonl,
)
from modules_basic.trials import check_trial_groups, make_trials, trial_table


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min", type=int, help=f"下限（既定 {config.PIXEL_COUNT_MIN}）")
    parser.add_argument("--max", type=int, help=f"上限（既定 {config.PIXEL_COUNT_MAX}）。必ず含める")
    parser.add_argument("--step", type=int, help=f"刻み（既定 {config.PIXEL_COUNT_STEP}）")
    parser.add_argument("--resume", type=Path, help="途中で止まった結果ディレクトリ")
    parser.add_argument(
        "--threads", type=int,
        help="PyTorchのCPUスレッド数。1台で複数を同時に動かすときに分け合う",
    )
    args = parser.parse_args(argv)
    if args.resume is not None and any(
        value is not None for value in (args.min, args.max, args.step)
    ):
        parser.error("--resume では範囲を指定できません（settings.json の範囲を使います）")
    return args


def main(args, results_dir):
    if config.MODE != "sim":
        raise RuntimeError("ピクセル数の最適化はsimモード専用です。config.MODE を 'sim' にしてください")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    check_trial_groups()

    joint_settings = JointTpSettings.from_config()
    trials = make_trials(config.PIXEL_COUNT_TRIALS)
    resume = args.resume is not None
    if resume:
        counts = load_settings(results_dir)["pixel_counts"]
    else:
        counts = pixel_counts(
            config.PIXEL_COUNT_MIN if args.min is None else args.min,
            config.PIXEL_COUNT_MAX if args.max is None else args.max,
            config.PIXEL_COUNT_STEP if args.step is None else args.step,
        )
    if max(counts) > config.CCD_SIZE ** 2:
        raise ValueError(f"上限がCCD画素数 {config.CCD_SIZE ** 2} を超えています")
    if min(counts) < config.NUM_CLASSES:
        raise ValueError(f"下限はクラス数 {config.NUM_CLASSES} 以上にしてください")

    conditions = learning_conditions(joint_settings)
    prepare_settings(results_dir, {
        "stage": "pixel_count",
        "pixel_counts": counts,
        "trials": trial_table(trials),
        **conditions,
    }, resume)

    runs_path = results_dir / "runs.jsonl"
    done = len(read_jsonl(runs_path))
    planned = len(counts) * len(trials)
    print(f"[SETUP] 結果: {results_dir}")
    print(f"[SETUP] ピクセル数 {len(counts)}点: {counts}")
    print(f"[SETUP] 試行 {len(trials)}回（試行{trials[0].index}〜{trials[-1].index}）  "
          f"学習 {planned}回（済み {done}回）  デバイス {config.DEVICE}  "
          f"スレッド {torch.get_num_threads()}")
    print_reproduction_block(
        r"uv run python c-SPSA\scripts\search_pixel_count.py "
        f"--resume {results_dir}",
        {"PIXEL_COUNT_TRIALS": config.PIXEL_COUNT_TRIALS,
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
    optical = OpticalSystem()
    try:
        evaluator = JointTpEvaluator(
            optical, train_dataset, search_index_map,
            validation_images, validation_labels, test_images, test_labels,
            tuple(config.CLASSIFIER_HIDDEN_DIMS), float(config.CLASSIFIER_DROPOUT),
            joint_settings, planned_evaluations=planned - done,
        )
        print(f"[SETUP] 評価方法: {evaluator.describe()}")
        run_pixel_counts(evaluator, counts, trials, runs_path)
    finally:
        optical.close()

    print("\n[DONE] 範囲内の全ピクセル数の学習が終わりました。次のコマンドで結果をまとめ、"
          "要求精度を当てはめてください（複数の結果ディレクトリを並べられます）:")
    print(r"       uv run python c-SPSA\scripts\select_pixel_count.py "
          f"{results_dir} --required-accuracy <要求精度[%]>")


if __name__ == "__main__":
    arguments = parse_args()
    directory = arguments.resume.resolve() if arguments.resume else new_results_dir(
        "pixel_count_search")
    raise SystemExit(run_with_log(
        lambda: main(arguments, directory),
        directory / "execution_log.txt",
        append=arguments.resume is not None,
    ))
