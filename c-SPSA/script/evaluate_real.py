"""ピクセル最適化ログを自動読取し、保存済みTPを実機で固定評価する。

引数で指定した``pixel_optimization_...``の``execution_log.txt``から、TP取得元、
推奨ピクセル数、推奨座標を読み取り、``MODE``をrealへ自動設定する。保存TPを
実機SLMへ表示し、実機強度でMLPだけを再学習する。最終評価には学習・モデル選択に
使っていないMNIST公式テストデータを使用する。
"""
from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch

from modules_basic import config, inspection, visualize
from modules_basic.datasets import indices_by_class, load_mnist
from modules_basic.execution_log import print_reproduction_block, tee_console_output
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.pixel_selection import select_random_pixels
from modules_basic.real_evaluation import (
    RealEvaluationSettings,
    selected_columns,
    subset_with_offset,
    train_real_classifier,
)


def parse_args(description=None):
    """ピクセル最適化結果ディレクトリまたは旧形式のsim結果を受け取る。"""
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument(
        "run_dir",
        type=Path,
        help=(
            "pixel_optimization_...結果ディレクトリ（推奨）。"
            "旧形式ではW_phase_final.pthを含むsim結果ディレクトリ"
        ),
    )
    return parser.parse_args()


def create_results_dir(prefix="real_evaluation"):
    """固定TP評価専用resultsディレクトリを新規作成する。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = config.RESULTS_ROOT / (
        f"{prefix}_Nslm{config.SLM_SIZE}_Nccd{config.CCD_SIZE}_{timestamp}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    return directory.resolve()


def load_source_run(requested):
    """指定結果から位相と分類器メタデータを検証して読み込む。"""
    run_dir = requested.resolve()
    phase_path = run_dir / "W_phase_final.pth"
    classifier_path = run_dir / "classifier_final.pth"
    missing = [path.name for path in (phase_path, classifier_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{run_dir}に必要なファイルがありません: {', '.join(missing)}"
        )

    phase = torch.load(phase_path, map_location=config.DEVICE, weights_only=True)
    checkpoint = torch.load(classifier_path, map_location="cpu", weights_only=False)
    if checkpoint.get("mode") != "sim":
        raise ValueError("TP取得元にはsimモードの実行結果を指定してください")
    if tuple(phase.shape) != (config.SLM_SIZE, config.SLM_SIZE):
        raise ValueError(
            f"保存TPの形状{tuple(phase.shape)}とSLM_SIZE={config.SLM_SIZE}が一致しません"
        )
    expected = {
        "num_classes": config.NUM_CLASSES,
        "slm_size": config.SLM_SIZE,
        "ccd_size": config.CCD_SIZE,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(
                f"チェックポイントの{key}={checkpoint.get(key)}と現在値={value}が一致しません"
            )
    return run_dir, phase, checkpoint


def resolve_evaluation_input(requested):
    """最適化ログを自動読取し、無ければ従来のconfig指定へフォールバックする。"""
    requested = requested.resolve()
    log_path = requested if requested.is_file() else requested / "execution_log.txt"
    if (
        log_path.exists() and requested.name.startswith("pixel_optimization_")
    ) or (
        requested.is_file()
        and requested.parent.name.startswith("pixel_optimization_")
    ):
        recommendation = load_pixel_optimization_result(requested)
        config.MLP_INPUT_PIXELS = recommendation.input_pixels
        config.MLP_PIXEL_INDICES = recommendation.pixel_indices
        return recommendation.source_run, recommendation
    return requested, None


def print_class_report(matrix):
    """クラス別の実機テスト精度を表示する。"""
    print("[EVAL] クラス別の識別結果:")
    for class_id in range(config.NUM_CLASSES):
        total = int(matrix[class_id].sum())
        correct = int(matrix[class_id, class_id])
        accuracy = 100 * correct / total if total else 0.0
        print(
            f"       クラス {class_id}: テスト {total}枚中 "
            f"{correct}枚正解 ({accuracy:.1f}%)"
        )


def save_summary(results_dir, source_run, settings, validation_accuracy, test_accuracy):
    """固定TP評価条件と結果をテキストで保存する。"""
    indices = tuple(int(index) for index in config.MLP_PIXEL_INDICES)
    coordinates = tuple(
        (index // config.CCD_SIZE, index % config.CCD_SIZE) for index in indices
    )
    summary = f"""c-SPSA 保存済みTPの固定評価
================================

生成時刻: {datetime.now().astimezone().isoformat(timespec='seconds')}
評価モード: {config.MODE}
TP取得元: {source_run}
固定CCDピクセル数: {len(indices)}
flatten後インデックス: {indices}
CCD座標 (row, col): {coordinates}
MLP隠れ層: {tuple(config.CLASSIFIER_HIDDEN_DIMS)}
Dropout: {config.CLASSIFIER_DROPOUT}
学習画像数/クラス: {settings.train_size_per_class}
検証画像数/クラス: {settings.validation_size_per_class}
テスト画像数/クラス: {settings.test_size_per_class}
検証精度: {validation_accuracy * 100:.2f}%
未使用テストデータでの最終精度: {test_accuracy * 100:.2f}%

この評価では保存済みTPを固定し、光学系から取得した選択画素の強度でMLPだけを
再学習しています。TPにc-SPSA更新は行っていません。
"""
    path = results_dir / "evaluation_summary.txt"
    path.write_text(summary, encoding="utf-8")
    print(f"[SAVE] {path}")


def main(args, results_dir, required_mode="real", command_name="evaluate_real.py"):
    """固定TPでの撮影、MLP校正、未使用テストデータ評価を順に行う。"""
    if required_mode is not None:
        config.MODE = required_mode
    if config.MODE not in {"sim", "real"}:
        raise RuntimeError("config.MODEは'sim'または'real'にしてください")
    settings = RealEvaluationSettings.from_config()
    settings.validate()
    source_request, recommendation = resolve_evaluation_input(args.run_dir)
    if config.MLP_PIXEL_INDICES is None:
        raise RuntimeError(
            "ピクセル最適化resultsディレクトリを指定するか、旧形式では"
            "MLP_PIXEL_INDICESを設定してください"
        )
    source_run, phase, source_checkpoint = load_source_run(source_request)
    if recommendation is not None:
        config.CLASSIFIER_HIDDEN_DIMS = tuple(source_checkpoint["hidden_dims"])
        config.CLASSIFIER_DROPOUT = float(source_checkpoint["dropout"])
    hidden_dims = tuple(config.CLASSIFIER_HIDDEN_DIMS)
    dropout = float(config.CLASSIFIER_DROPOUT)
    source_hidden_dims = tuple(source_checkpoint["hidden_dims"])
    source_dropout = float(source_checkpoint["dropout"])

    # visualizeの既存保存関数を今回の専用ディレクトリへ向ける。
    config.RESULTS_DIR = results_dir
    command_input = recommendation.results_dir if recommendation is not None else source_run
    try:
        command_argument = command_input.relative_to(config.PROJECT_DIR.parent)
    except ValueError:
        command_argument = command_input
    command = f"uv run python c-SPSA\\script\\{command_name} {command_argument}"
    print_reproduction_block(
        command,
        {
            "MODE": config.MODE,
            "MLP_INPUT_PIXELS": config.MLP_INPUT_PIXELS,
            "MLP_PIXEL_INDICES": config.MLP_PIXEL_INDICES,
        },
        notes=[
            *(
                [f"config自動読取元: {recommendation.log_path}"]
                if recommendation is not None
                else ["config読取: config.py（旧形式）"]
            ),
            f"TP: 固定（取得元: {source_run}）",
            "MLP: 光学系から取得した強度で再学習",
        ],
    )
    print(f"[SETUP] モード: {config.MODE} / デバイス: {config.DEVICE}")
    print(f"[SETUP] TP取得元: {source_run}")
    print(f"[SETUP] 保存先: {results_dir}")
    print(f"[SETUP] 固定TP・固定CCD座標={config.MLP_INPUT_PIXELS}px")
    print(f"[SETUP] MLP隠れ層={list(hidden_dims)}  Dropout={dropout}")
    if hidden_dims != source_hidden_dims or dropout != source_dropout:
        print(
            "[WARN] 現在のMLP構成が座標最適化元と異なります: "
            f"元 hidden={list(source_hidden_dims)}, dropout={source_dropout}"
        )
    print(
        f"[SETUP] 1クラスあたり train/validation/test="
        f"{settings.train_size_per_class}/{settings.validation_size_per_class}/"
        f"{settings.test_size_per_class}"
    )

    class_pixels, n_inputs = select_random_pixels()
    if n_inputs != config.MLP_INPUT_PIXELS:
        raise RuntimeError("固定CCD座標数とMLP入力数が一致しません")
    visualize.save_pixel_selection(class_pixels)
    columns = selected_columns(class_pixels)

    print("\n[DATA] MNISTを読み込んでいます...")
    train_dataset, test_dataset = load_mnist()
    train_index_map = indices_by_class(train_dataset)
    test_index_map = indices_by_class(test_dataset)
    train_images, train_labels = subset_with_offset(
        train_dataset, train_index_map, 0, settings.train_size_per_class
    )
    validation_images, validation_labels = subset_with_offset(
        train_dataset,
        train_index_map,
        settings.train_size_per_class,
        settings.validation_size_per_class,
    )
    test_images, test_labels = subset_with_offset(
        test_dataset, test_index_map, 0, settings.test_size_per_class
    )

    print(f"\n[CAPTURE] 保存済みTPを固定して{config.MODE}モードで強度を取得します")
    optical = OpticalSystem()
    try:
        print(f"[CAPTURE] 学習データ: {len(train_labels)}枚")
        train_pool = capture_feature_pool(
            optical, train_images, phase, settings.capture_batch_size
        )
        print(f"[CAPTURE] 検証データ: {len(validation_labels)}枚")
        validation_pool = capture_feature_pool(
            optical, validation_images, phase, settings.capture_batch_size
        )
        print(f"[CAPTURE] テストデータ: {len(test_labels)}枚")
        test_pool = capture_feature_pool(
            optical, test_images, phase, settings.capture_batch_size
        )
    finally:
        optical.close()

    train_features = train_pool[:, columns]
    validation_features = validation_pool[:, columns]
    test_features = test_pool[:, columns]
    print(
        f"\n[TRAIN] TPを固定し、実機特徴でMLPだけを学習します "
        f"(最大{settings.epochs} epoch, patience={settings.early_stopping_patience})"
    )
    model, validation_accuracy, test_accuracy, _, matrix = train_real_classifier(
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        test_features,
        test_labels,
        hidden_dims,
        dropout,
        settings,
    )
    print(f"[EVAL] 検証精度: {validation_accuracy * 100:.2f}%")
    print(f"[EVAL] 未使用テストデータでの{config.MODE}精度: {test_accuracy * 100:.2f}%")
    print_class_report(matrix)

    visualize.save_confusion_matrix(matrix)
    visualize.save_class_intensity_distributions(
        test_pool.reshape(-1, config.CCD_SIZE, config.CCD_SIZE),
        test_labels,
        class_pixels,
    )

    fixed_phase_path = results_dir / "W_phase_fixed.pth"
    torch.save(phase.detach().cpu(), fixed_phase_path)
    print(f"[SAVE] {fixed_phase_path}")
    classifier_path = results_dir / f"classifier_{config.MODE}_final.pth"
    torch.save(
        {
            "model_type": type(model).__name__,
            "state_dict": model.state_dict(),
            "input_dim": n_inputs,
            "hidden_dims": model.hidden_dims,
            "dropout": model.dropout,
            "num_classes": config.NUM_CLASSES,
            "class_pixels": [pixels.detach().cpu() for pixels in class_pixels],
            "mode": config.MODE,
            "slm_size": config.SLM_SIZE,
            "ccd_size": config.CCD_SIZE,
            "source_run": str(source_run),
            "source_model_type": source_checkpoint.get("model_type"),
            "validation_accuracy": validation_accuracy,
            "test_accuracy": test_accuracy,
        },
        classifier_path,
    )
    print(f"[SAVE] {classifier_path}")
    inspection.report_phase(phase, name="W_phase_fixed", source=fixed_phase_path)
    save_summary(results_dir, source_run, settings, validation_accuracy, test_accuracy)
    print(f"\n[DONE] {config.MODE}モードでの固定TP評価完了")


def run_with_log(
    args,
    required_mode="real",
    result_prefix="real_evaluation",
    command_name="evaluate_real.py",
):
    """端末出力を専用resultsディレクトリのログへ同時保存する。"""
    results_dir = create_results_dir(result_prefix)
    exit_code = 0
    with tee_console_output(results_dir / "execution_log.txt") as log_path:
        started_at = datetime.now().astimezone()
        print(f"[LOG] 実行ログ: {log_path}")
        print(f"[LOG] 開始時刻: {started_at.isoformat(timespec='seconds')}")
        try:
            main(
                args,
                results_dir,
                required_mode=required_mode,
                command_name=command_name,
            )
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
