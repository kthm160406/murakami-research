"""段階2: ピクセル数を固定して、MLPに入力するCCD座標を探索する（simモード専用）。

段階1で決めたピクセル数を ``--input-pixels`` で渡す。候補ごとにTPとMLPを
初期状態から学習し直すため計算量が大きく、GPUでの実行を前提にする。
手順は :mod:`modules_basic.coordinate_search_pipeline` を参照。

止まった場合は ``--resume <結果ディレクトリ>`` で続きから再開する
（ピクセル数と設定は ``settings.json`` から読む）。

結果ディレクトリの ``execution_log.txt`` には推奨座標が書かれ、
``basic_cspsa.py --pixel-optimization-results`` と
``compare_pixel_coordinates.py`` がそのまま読み取る。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch

from modules_basic import config
from modules_basic.coordinate_search_pipeline import PipelineSettings, run_coordinate_pipeline
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.execution_log import run_with_log
from modules_basic.mask_evaluators import JointTpEvaluator, JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import STANDALONE_MARKER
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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-pixels", type=int, help="段階1で決めたピクセル数")
    group.add_argument("--resume", type=Path, help="途中で止まった結果ディレクトリ")
    parser.add_argument("--threads", type=int, help="PyTorchのCPUスレッド数")
    return parser.parse_args(argv)


def main(args, results_dir):
    if config.MODE != "sim":
        raise RuntimeError("座標の最適化はsimモード専用です。config.MODE を 'sim' にしてください")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    check_trial_groups()
    print(STANDALONE_MARKER + "（学習結果は使用しません）")

    resume = args.resume is not None
    input_pixels = (load_settings(results_dir)["input_pixels"] if resume
                    else args.input_pixels)
    joint_settings = JointTpSettings.from_config()
    settings = PipelineSettings.from_config()
    eval_trials = make_trials(config.COORD_EVAL_TRIALS)
    final_trials = make_trials(config.COORD_FINAL_TRIALS)
    prepare_settings(results_dir, {
        "stage": "coordinates",
        "input_pixels": input_pixels,
        "eval_trials": trial_table(eval_trials),
        "final_trials": trial_table(final_trials),
        **settings.as_dict(),
        **learning_conditions(joint_settings),
    }, resume)

    available = config.CCD_SIZE ** 2
    settings.validate(available, input_pixels)
    planned = (settings.planned_masks(available, input_pixels) * len(eval_trials)
               + settings.final_top_masks * len(final_trials))
    done = (len(read_jsonl(results_dir / "evaluations.jsonl")) * len(eval_trials)
            + len(read_jsonl(results_dir / "final.jsonl")))
    print(f"[SETUP] 結果: {results_dir}")
    print(f"[SETUP] ピクセル数 {input_pixels}  絞り込み {settings.screen_masks(available, input_pixels)}マスク  "
          f"ベイズ最適化 {len(settings.bo_run_seeds)}回 × {settings.bo_evaluations}マスク  "
          f"再度の最適化 {settings.rebo_evaluations}マスク  最終確認 {settings.final_top_masks}マスク")
    print(f"[SETUP] 学習回数（最大） {planned}回（済み {done}回）  デバイス {config.DEVICE}  "
          f"スレッド {torch.get_num_threads()}")
    print(r"[REPRODUCE] uv run python c-SPSA\scripts\search_pixel_coordinates.py "
          f"--resume {results_dir}")
    print("[REPRODUCE] 全条件は settings.json に保存しています")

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
        columns = run_coordinate_pipeline(
            evaluator, input_pixels, settings, eval_trials, final_trials, results_dir
        )
    finally:
        optical.close()

    coordinates = tuple((index // config.CCD_SIZE, index % config.CCD_SIZE)
                        for index in columns)
    print(f"\n推奨ピクセル数: {input_pixels}")
    print(f"推奨ピクセル座標 (row, col): {coordinates}")
    print(f"config貼り付け用: MLP_PIXEL_INDICES = {tuple(columns)}")
    print("[DONE] 次のコマンドで、ランダム座標との比較実験ができます:")
    print(r"       uv run python c-SPSA\scripts\compare_pixel_coordinates.py "
          f"{results_dir}")


if __name__ == "__main__":
    arguments = parse_args()
    directory = arguments.resume.resolve() if arguments.resume else new_results_dir(
        "coordinate_search")
    raise SystemExit(run_with_log(
        lambda: main(arguments, directory),
        directory / "execution_log.txt",
        append=arguments.resume is not None,
    ))
