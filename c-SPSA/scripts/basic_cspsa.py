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
import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from modules_basic import config, inspection, visualize
from modules_basic.datasets import indices_by_class, load_mnist, make_subset
from modules_basic.execution_log import print_reproduction_block, tee_console_output
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result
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


def parse_args():
    """実行モードと任意のピクセル最適化結果を受け取る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("sim", "real"),
        help="光学系モード。省略時はconfig.MODEを使用",
    )
    parser.add_argument(
        "--pixel-optimization-results",
        type=Path,
        help=(
            "pixel_optimization_...結果ディレクトリ。指定時はexecution_log.txtから"
            "MLP入力数と座標を自動読取"
        ),
    )
    parser.add_argument(
        "--random-pixel-coordinates",
        action="store_true",
        help=(
            "最適化ログから入力数とMLP構成だけを読み、座標はランダム選択。"
            "最適化座標との同一クラスタ比較用"
        ),
    )
    return parser.parse_args()


def configure_runtime(args):
    """CLI指定をconfigへ一時反映し、再現コマンドと読取結果を返す。"""
    if args.mode is not None:
        config.MODE = args.mode
    recommendation = None
    if args.pixel_optimization_results is not None:
        recommendation = load_pixel_optimization_result(
            args.pixel_optimization_results
        )
        config.MLP_INPUT_PIXELS = recommendation.input_pixels
        config.MLP_PIXEL_INDICES = (
            None if args.random_pixel_coordinates else recommendation.pixel_indices
        )
        source_checkpoint = torch.load(
            recommendation.source_run / "classifier_final.pth",
            map_location="cpu",
            weights_only=False,
        )
        expected = {
            "num_classes": config.NUM_CLASSES,
            "slm_size": config.SLM_SIZE,
            "ccd_size": config.CCD_SIZE,
        }
        for key, value in expected.items():
            if source_checkpoint.get(key) != value:
                raise ValueError(
                    f"最適化元の{key}={source_checkpoint.get(key)}と現在値={value}が一致しません"
                )
        config.CLASSIFIER_HIDDEN_DIMS = tuple(source_checkpoint["hidden_dims"])
        config.CLASSIFIER_DROPOUT = float(source_checkpoint["dropout"])
    elif args.random_pixel_coordinates:
        config.MLP_PIXEL_INDICES = None

    # MODEはconfig import後に上書きされるため、通常学習の保存先も再計算する。
    config.RUN_NAME = (
        f"{config.MODE}_Nslm{config.SLM_SIZE}_Nccd{config.CCD_SIZE}_"
        f"{config.RUN_TIMESTAMP}"
    )
    config.RESULTS_DIR = config.RESULTS_ROOT / config.RUN_NAME

    parts = [r"uv run python c-SPSA\scripts\basic_cspsa.py"]
    if args.mode is not None:
        parts.extend(["--mode", args.mode])
    if recommendation is not None:
        try:
            argument = recommendation.results_dir.relative_to(config.PROJECT_DIR.parent)
        except ValueError:
            argument = recommendation.results_dir
        parts.extend(["--pixel-optimization-results", str(argument)])
    if args.random_pixel_coordinates:
        parts.append("--random-pixel-coordinates")
    return " ".join(parts), recommendation


def main(reproduction_command=None, recommendation=None):
    if reproduction_command is None:
        reproduction_command = r"uv run python c-SPSA\scripts\basic_cspsa.py"
    reproduction_notes = []
    if recommendation is not None:
        reproduction_notes.append(f"config自動読取元: {recommendation.log_path}")
        if config.MLP_PIXEL_INDICES is None:
            reproduction_notes.append(
                "CCD座標: 最適化ログと同じ入力数でランダム選択"
            )
        else:
            reproduction_notes.append("CCD座標: 最適化ログの推奨座標を使用")
    else:
        reproduction_notes.append("config読取: config.py")
    reproduction_notes.extend([
        "TP: ランダム初期化し、c-SPSAで更新（固定しない）",
        "MLP: ランダム初期化し、Adamで更新",
    ])
    print_reproduction_block(
        reproduction_command,
        {
            "MODE": config.MODE,
            "NUM_CLUSTERS": config.NUM_CLUSTERS,
            "INITIAL_PHASE_SEED": config.INITIAL_PHASE_SEED,
            "CLUSTER_KMEANS_SEED": config.CLUSTER_KMEANS_SEED,
            "MLP_INPUT_PIXELS": config.MLP_INPUT_PIXELS,
            "MLP_PIXEL_INDICES": config.MLP_PIXEL_INDICES,
            "PIXEL_SELECTION_SEED": config.PIXEL_SELECTION_SEED,
        },
        notes=reproduction_notes,
    )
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
        predictions, test_intensity = trainer.predict_with_intensity(test_images)
        accuracy = 100 * (predictions == test_labels).float().mean().item()
        print(f"[EVAL] テスト精度: {accuracy:.2f}%  "
              f"(訓練ベスト: {trainer.best_accuracy:.2f}%)")

        # クラス別の識別結果（混同行列）を表として出力する
        matrix = confusion_matrix(test_labels.cpu().numpy(), predictions.cpu().numpy())
        print_class_report(matrix)

        # --- 5. 結果保存 ---
        visualize.save_training_curves(trainer.loss_log, trainer.accuracy_log)
        visualize.save_confusion_matrix(matrix)
        visualize.save_class_intensity_distributions(
            test_intensity,
            test_labels,
            trainer.class_pixels,
        )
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
            "initial_phase_seed": config.INITIAL_PHASE_SEED,
            "cluster_kmeans_seed": config.CLUSTER_KMEANS_SEED,
            "cluster_partition_id": trainer.cluster_partition_id,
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


def run_with_log(args=None):
    """通常実行の端末出力をresults内のテキストログへ同時保存する。"""
    if args is None:
        args = argparse.Namespace(
            mode=None,
            pixel_optimization_results=None,
            random_pixel_coordinates=False,
        )
    reproduction_command, recommendation = configure_runtime(args)
    log_path = config.RESULTS_DIR / "execution_log.txt"
    exit_code = 0
    with tee_console_output(log_path) as resolved_log_path:
        started_at = datetime.now().astimezone()
        print(f"[LOG] 実行ログ: {resolved_log_path}")
        print(f"[LOG] 開始時刻: {started_at.isoformat(timespec='seconds')}")
        try:
            main(reproduction_command, recommendation)
        except KeyboardInterrupt:
            exit_code = 130
            print("\n[ERROR] ユーザー操作により実行が中断されました", file=sys.stderr)
            traceback.print_exc()
        except BaseException:
            exit_code = 1
            print("\n[ERROR] 実行中に例外が発生しました", file=sys.stderr)
            traceback.print_exc()
        finally:
            finished_at = datetime.now().astimezone()
            elapsed = (finished_at - started_at).total_seconds()
            print(f"[LOG] 終了時刻: {finished_at.isoformat(timespec='seconds')}")
            print(f"[LOG] 実行時間: {elapsed:.1f}秒 / 終了コード: {exit_code}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_with_log(parse_args()))
