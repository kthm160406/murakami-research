"""c-SPSA 基本動作確認スクリプト。

MNISTの2クラス分類を題材に、SLM位相パターンをc-SPSAで最適化する。
実行モード（MATLAB実機 / シミュレーション）は modules_basic/config.py の
MODE で切り替える。ハイパーパラメータもすべて config.py にまとまっている。

流れ:
    1. MNISTを読み込む
    2. 光学系を初期化する（realモードならMATLAB Engineを起動）
    3. c-SPSAでSLM位相を、AdamでMLP分類器を同時に学習する
    4. テストデータで精度を評価する
    5. 学習曲線、学習済み位相、MLPチェックポイントを results/ に保存する
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from modules_basic import config, inspection, visualize
from modules_basic.datasets import indices_by_class, load_mnist, make_subset
from modules_basic.optics import OpticalSystem
from modules_basic.trainer import Trainer


def confusion_matrix(true_labels, pred_labels):
    """行=実際のクラス、列=予測クラス の混同行列（枚数）を作る。"""
    n = config.NUM_CLASSES
    matrix = np.zeros((n, n), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        matrix[t, p] += 1
    return matrix


def print_class_report(matrix):
    """クラスごとの「テスト枚数・正解数・正解率」を表としてコンソールに表示する。"""
    print("[EVAL] クラス別の識別結果:")
    for c in range(config.NUM_CLASSES):
        total = matrix[c].sum()
        correct = matrix[c, c]
        rate = 100 * correct / total if total > 0 else 0.0
        print(f"       クラス {c}: テスト {total}枚中 {correct}枚正解 ({rate:.1f}%)")


def main():
    print(f"[SETUP] モード: {config.MODE} / デバイス: {config.DEVICE}")
    print(f"[SETUP] SLM={config.SLM_SIZE}px  CCD={config.CCD_SIZE}px  "
          f"クラス数={config.NUM_CLASSES}  クラスタ数={config.NUM_CLUSTERS}  "
          f"エポック数={config.EPOCHS}")
    hidden_dims = getattr(config, "CLASSIFIER_HIDDEN_DIMS", (32,))
    dropout = getattr(config, "CLASSIFIER_DROPOUT", 0.0)
    print(f"[SETUP] MLP入力={config.MLP_INPUT_PIXELS}px  "
          f"隠れ層={list(hidden_dims)}  Dropout={dropout}")
    print(f"[SETUP] 保存先: {config.RESULTS_DIR}")

    # --- 1. データ準備 ---
    print("\n[DATA] MNISTを読み込んでいます...")
    train_dataset, test_dataset = load_mnist()
    train_index_map = indices_by_class(train_dataset)
    test_index_map = indices_by_class(test_dataset)

    test_images, test_labels = make_subset(
        test_dataset, test_index_map, config.TEST_SIZE_PER_CLASS)
    print(f"[DATA] テストデータ: {len(test_labels)}枚")

    # --- 2. 光学系初期化 ---
    optical = OpticalSystem()

    try:
        # --- 3. 学習 ---
        trainer = Trainer(optical, train_dataset, train_index_map)
        trainer.run(config.EPOCHS)
        print(f"\n[TRAIN] 学習完了: 訓練ベスト精度 {trainer.best_accuracy:.2f}%")

        # --- 4. テスト評価 ---
        print(f"\n[EVAL] テストデータ {len(test_labels)}枚で評価します")
        predictions = trainer.predict(test_images)
        accuracy = 100 * (predictions == test_labels).float().mean().item()
        print(f"[EVAL] テスト精度: {accuracy:.2f}%  "
              f"(訓練ベスト: {trainer.best_accuracy:.2f}%)")

        # クラス別の識別結果（混同行列）を表として出力する
        matrix = confusion_matrix(test_labels.cpu().numpy(), predictions.cpu().numpy())
        print_class_report(matrix)

        # --- 5. 結果保存 ---
        visualize.save_training_curves(trainer.loss_log, trainer.accuracy_log)
        visualize.save_confusion_matrix(matrix)
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        phase_path = config.RESULTS_DIR / "W_phase_final.pth"
        torch.save(trainer.W, phase_path)
        print(f"[SAVE] {phase_path}")

        # MLPだけでなく、その入力を決める選択ピクセルも同時に保存する。
        # これらが揃って初めて、学習後の分類器を同じ条件で再構築できる。
        classifier_path = config.RESULTS_DIR / "classifier_final.pth"
        torch.save({
            "model_type": type(trainer.classifier).__name__,
            "state_dict": trainer.classifier.state_dict(),
            "input_dim": sum(len(pixels) for pixels in trainer.class_pixels),
            "hidden_dims": trainer.classifier.hidden_dims,
            "dropout": trainer.classifier.dropout,
            "num_classes": config.NUM_CLASSES,
            "class_pixels": [pixels.detach().cpu() for pixels in trainer.class_pixels],
            "mode": config.MODE,
            "slm_size": config.SLM_SIZE,
            "ccd_size": config.CCD_SIZE,
        }, classifier_path)
        print(f"[SAVE] {classifier_path}")

        # 位相パターンの統計表示＋図（虹色・グレースケール両方）を同時に出力
        inspection.report_phase(trainer.W, name="W_phase_final", source=phase_path)

    finally:
        # 途中でエラーが起きてもMATLAB Engineは必ず終了させる
        optical.close()

    print("\n[DONE] 完了")


if __name__ == "__main__":
    main()
