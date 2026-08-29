"""学習済みc-SPSAモデルのMLP入力ピクセル数をsimモードで探索する。

``basic_cspsa.py`` とは独立して実行する後処理スクリプト。保存済みSLM位相と
シミュレーション用TMを使い、カメラ全画素からMLPへ接続する入力ノード数を
Optuna TPEで探索する。探索に関する数値はすべて ``modules_basic/config.py`` で
設定する。探索後は未使用のMNIST公式テストデータで採用ピクセル数を評価し、
最終テスト精度と推奨ピクセル数をターミナルへ表示する。

引数なしでは、``classifier_final.pth`` と ``W_phase_final.pth`` の両方を含む
最新のsim実行結果を自動選択する。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch

from modules_basic import config
from modules_basic.datasets import indices_by_class, load_mnist
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import (
    PixelSearchSettings,
    capture_feature_pool,
    evaluate_selected_input_nodes,
    run_tpe_search,
)


def parse_args():
    """結果ディレクトリだけをコマンドラインから受け取る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="basic_cspsa.py のsim結果ディレクトリ（省略時は最新）",
    )
    return parser.parse_args()


def find_run_dir(requested):
    """必要な2つのチェックポイントを持つ結果ディレクトリを返す。"""
    if requested is not None:
        run_dir = requested.resolve()
        required = [run_dir / "W_phase_final.pth", run_dir / "classifier_final.pth"]
        missing = [path.name for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"{run_dir} に必要なファイルがありません: {', '.join(missing)}"
            )
        return run_dir

    candidates = [
        directory
        for directory in config.RESULTS_ROOT.iterdir()
        if directory.is_dir()
        and directory.name.startswith("sim_")
        and (directory / "W_phase_final.pth").exists()
        and (directory / "classifier_final.pth").exists()
    ]
    if not candidates:
        raise FileNotFoundError(
            "W_phase_final.pth と classifier_final.pth を含むsim実行結果がありません"
        )
    return max(candidates, key=lambda directory: directory.stat().st_mtime).resolve()


def subset_with_offset(dataset, index_map, start, n_per_class):
    """各クラスの指定オフセットから重複しないサンプルを取り出す。"""
    selected = []
    for class_id in range(config.NUM_CLASSES):
        candidates = index_map[class_id]
        end = start + n_per_class
        if end > len(candidates):
            raise ValueError(
                f"クラス{class_id}のサンプル数が不足しています: "
                f"必要={end}, 利用可能={len(candidates)}"
            )
        selected.extend(candidates[start:end])
    images = torch.stack([dataset[index][0] for index in selected])
    labels = torch.tensor([dataset[index][1] for index in selected], dtype=torch.long)
    return images, labels


def build_feature_data(phase):
    """固定位相とTMで学習・検証・最終テスト用の全CCD画素特徴を取得する。

    MNIST公式訓練データ内で探索用の学習セットと検証セットを重複なく分ける。
    MNIST公式テストデータはTPE探索に渡さず、採用ピクセル数の最終評価だけに使う。
    """
    train_dataset, test_dataset = load_mnist()
    train_index_map = indices_by_class(train_dataset)
    test_index_map = indices_by_class(test_dataset)

    train_images, train_labels = subset_with_offset(
        train_dataset,
        train_index_map,
        0,
        config.PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS,
    )
    validation_images, validation_labels = subset_with_offset(
        train_dataset,
        train_index_map,
        config.PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS,
        config.PIXEL_SEARCH_VALIDATION_SIZE_PER_CLASS,
    )
    test_images, test_labels = subset_with_offset(
        test_dataset,
        test_index_map,
        0,
        config.PIXEL_SEARCH_TEST_SIZE_PER_CLASS,
    )

    optical = OpticalSystem()
    try:
        train_pool = capture_feature_pool(
            optical,
            train_images,
            phase,
            config.PIXEL_SEARCH_CAPTURE_BATCH_SIZE,
        )
        validation_pool = capture_feature_pool(
            optical,
            validation_images,
            phase,
            config.PIXEL_SEARCH_CAPTURE_BATCH_SIZE,
        )
        test_pool = capture_feature_pool(
            optical,
            test_images,
            phase,
            config.PIXEL_SEARCH_CAPTURE_BATCH_SIZE,
        )
    finally:
        optical.close()

    return (
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        test_pool,
        test_labels,
    )


def main():
    args = parse_args()

    # 最適化工程はTMを使うsimモード専用。実機を初期化する前に停止させる。
    if config.MODE != "sim":
        raise RuntimeError(
            "ピクセル数最適化はsimモード専用です。config.MODEを'sim'にしてください"
        )

    run_dir = find_run_dir(args.run_dir)
    checkpoint = torch.load(
        run_dir / "classifier_final.pth", map_location="cpu", weights_only=False
    )
    phase = torch.load(
        run_dir / "W_phase_final.pth", map_location=config.DEVICE, weights_only=True
    )

    source_mode = checkpoint.get("mode", run_dir.name.split("_", maxsplit=1)[0])
    if source_mode != "sim":
        raise RuntimeError(f"simモードの学習結果を指定してください: {run_dir}")
    if tuple(phase.shape) != (config.SLM_SIZE, config.SLM_SIZE):
        raise ValueError(
            f"位相形状{tuple(phase.shape)}と SLM_SIZE={config.SLM_SIZE} が一致しません"
        )
    if checkpoint.get("model_type") != "MLPClassifier":
        raise ValueError(f"未対応の分類器です: {checkpoint.get('model_type')}")
    if checkpoint.get("num_classes") != config.NUM_CLASSES:
        raise ValueError("チェックポイントと config.NUM_CLASSES が一致しません")

    settings = PixelSearchSettings.from_config()
    settings.validate(config.CCD_SIZE ** 2)
    hidden_dims = tuple(checkpoint["hidden_dims"])
    dropout = float(checkpoint["dropout"])

    (
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        test_pool,
        test_labels,
    ) = build_feature_data(phase)
    _, selected_trial, _ = run_tpe_search(
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        hidden_dims,
        dropout,
        settings,
    )

    mean_test_accuracy, std_test_accuracy, _ = evaluate_selected_input_nodes(
        selected_trial.params["input_nodes"],
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        test_pool,
        test_labels,
        hidden_dims,
        dropout,
        settings,
    )

    print(
        f"\n最終テスト精度: {mean_test_accuracy * 100:.2f}% "
        f"± {std_test_accuracy * 100:.2f}%"
    )
    print(f"\n推奨ピクセル数: {selected_trial.params['input_nodes']}")


if __name__ == "__main__":
    main()
