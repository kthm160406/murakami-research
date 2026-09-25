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

import torch

from modules_basic import config
from modules_basic.datasets import indices_by_class, load_mnist, make_subset
from modules_basic.execution_log import print_reproduction_block, tee_console_output
from modules_basic.experiment import run_training_experiment
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result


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
        if recommendation.source_run is None:
            # --joint-tp の探索は過去の学習結果を使わないため、照合できる
            # チェックポイントが存在しない。MLP構成はconfig.pyの値を使う。
            print(
                "[SETUP] 最適化はTP非固定で行われたため、MLP構成はconfig.pyの値を"
                f"使います: hidden_dims={tuple(config.CLASSIFIER_HIDDEN_DIMS)} "
                f"dropout={float(config.CLASSIFIER_DROPOUT)}"
            )
        else:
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
                        f"最適化元の{key}={source_checkpoint.get(key)}と"
                        f"現在値={value}が一致しません"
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
        # --- 3. 学習・評価・保存 ---
        # 中身は modules_basic/experiment.py にあり、比較実験
        # （compare_pixel_coordinates.py）と同じ処理を共有する。
        run_training_experiment(
            optical, train_dataset, train_index_map, test_images, test_labels
        )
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
