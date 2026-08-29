"""学習済みc-SPSAモデルのMLP入力ピクセル数をsimモードで探索する。

``basic_cspsa.py`` とは独立して実行する後処理スクリプト。保存済みSLM位相と
シミュレーション用TMを使い、カメラ全画素からMLPへ接続する入力ノード数を
Optuna TPEで探索する。入力数の決定後は、頻度事前とBayesianRidge-UCBを使う
組合せベイズ最適化でCCD座標を探索する。探索に関する数値はすべて
``modules_basic/config.py`` で設定する。最後に未使用のMNIST公式テストデータで
固定座標を評価し、最終テスト精度、推奨ピクセル数、推奨座標を表示する。

引数なしでは、``classifier_final.pth`` と ``W_phase_final.pth`` の両方を含む
最新のsim実行結果を自動選択する。
"""
from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch

from modules_basic import config
from modules_basic.coordinate_optimization import (
    CoordinateSearchSettings,
    evaluate_fixed_mask,
    run_coordinate_bayesian_search,
)
from modules_basic.datasets import indices_by_class, load_mnist
from modules_basic.execution_log import tee_console_output
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import (
    PixelSearchSettings,
    capture_feature_pool,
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


def create_optimization_results_dir():
    """今回の最適化専用resultsディレクトリを新規作成する。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = config.RESULTS_ROOT / (
        f"pixel_optimization_Nslm{config.SLM_SIZE}_Nccd{config.CCD_SIZE}_{timestamp}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    return directory.resolve()


def write_recommended_config(
    results_dir,
    source_run,
    input_nodes,
    flat_indices,
    coordinates,
    hidden_dims,
    dropout,
    coordinate_validation_accuracy,
    final_evaluation,
):
    """探索結果とconfig.pyへの反映手順をUTF-8テキストで保存する。"""
    try:
        optimization_argument = Path(results_dir).resolve().relative_to(
            config.PROJECT_DIR.parent
        )
    except ValueError:
        optimization_argument = Path(results_dir).resolve()
    text = f"""c-SPSA ピクセル最適化結果
================================

生成時刻: {datetime.now().astimezone().isoformat(timespec='seconds')}
使用した学習結果: {source_run}
座標探索時の最高検証精度: {coordinate_validation_accuracy * 100:.2f}%
最終検証精度: {final_evaluation.mean_validation_accuracy * 100:.2f}% ± {final_evaluation.std_validation_accuracy * 100:.2f}%
未使用テストデータでの最終精度: {final_evaluation.mean_test_accuracy * 100:.2f}% ± {final_evaluation.std_test_accuracy * 100:.2f}%

推奨値
------
ピクセル数: {input_nodes}
flatten後インデックス: {flat_indices}
CCD座標 (row, col): {coordinates}

自動読取される設定
------------------
固定TP評価コマンドはexecution_log.txtから次の値を自動的に読み取ります。

MLP_INPUT_PIXELS = {input_nodes}
MLP_PIXEL_INDICES = {flat_indices}

MLP_PIXEL_INDICESはCCD強度画像を1次元化したときのインデックスです。
index = row * CCD_SIZE + col の関係になっています。

TPを固定せずsimで再学習
-----------------------
MODE・入力数・座標はコマンドと最適化ログから自動設定されます。

uv run python c-SPSA\\script\\basic_cspsa.py --mode sim --pixel-optimization-results {optimization_argument}

TPを固定せず実機で再学習
------------------------
実機PCで次を実行してください。

uv run python c-SPSA\\script\\basic_cspsa.py --mode real --pixel-optimization-results {optimization_argument}

保存済みTPを固定したsim評価
--------------------------
config.pyのMODE・MLP_INPUT_PIXELS・MLP_PIXEL_INDICESは変更せず、
リポジトリルートで次を実行してください。

uv run python c-SPSA\\script\\evaluate_fixed_phase.py {optimization_argument}

保存済みTPを固定した実機評価
----------------------------
実機PCでconfig.pyのMODE・MLP_INPUT_PIXELS・MLP_PIXEL_INDICESは変更せず、
リポジトリルートで次を実行してください。

uv run python c-SPSA\\script\\evaluate_real.py {optimization_argument}

注意事項
--------
・この座標は「使用した学習結果」に保存されたTPと、現在のTMに対して最適化されています。
・basic_cspsa.pyを再実行すると、推奨座標を固定してTPとMLPを最初から再学習します。
  そのため、ここに記録された後処理での最終精度と完全には一致しない場合があります。
・ランダム座標選択へ戻す場合は MLP_PIXEL_INDICES = None としてください。
・最終テストデータは座標探索には使わず、全ての決定後の評価だけに使用しています。
"""
    output_path = Path(results_dir) / "recommended_config.txt"
    output_path.write_text(text, encoding="utf-8")
    print(f"[SAVE] {output_path}")
    return output_path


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


def main(args, optimization_results_dir):
    """ピクセル数・座標の探索を実行し、設定ガイドを保存する。"""
    # 最適化工程はTMを使うsimモード専用。実機を初期化する前に停止させる。
    if config.MODE != "sim":
        raise RuntimeError(
            "ピクセル数最適化はsimモード専用です。config.MODEを'sim'にしてください"
        )

    run_dir = find_run_dir(args.run_dir)
    print(f"[SETUP] 使用する学習結果: {run_dir}")
    print(f"[SETUP] 最適化結果保存先: {optimization_results_dir}")
    print("[FLOW] 1/5 固定TPとTMで学習・検証・最終テスト特徴を取得")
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
    coordinate_settings = CoordinateSearchSettings.from_config()
    hidden_dims = tuple(checkpoint["hidden_dims"])
    dropout = float(checkpoint["dropout"])
    original_columns = torch.cat([
        torch.as_tensor(pixels, dtype=torch.long)
        for pixels in checkpoint["class_pixels"]
    ]).unique()
    print(
        f"[SETUP] 数探索: {settings.min_input_nodes}～{settings.max_input_nodes}px  "
        f"TPE={settings.n_trials}試行  目標精度={settings.accuracy_threshold * 100:.2f}%"
    )
    print(
        f"[SETUP] 座標探索: frequency={coordinate_settings.frequency_masks}  "
        f"候補座標={coordinate_settings.candidate_pool_size}  "
        f"BO={coordinate_settings.bo_initial_masks}+{coordinate_settings.bo_trials}"
    )
    print(
        f"[SETUP] 探索MLP: hidden_dims={hidden_dims}  dropout={dropout}  "
        f"最大epoch={settings.epochs}  patience={settings.early_stopping_patience}"
    )

    (
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        test_pool,
        test_labels,
    ) = build_feature_data(phase)
    print("[FLOW] 2/5 TPE代理モデルで入力ピクセル数を探索")
    _, selected_trial, _ = run_tpe_search(
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        hidden_dims,
        dropout,
        settings,
    )

    selected_input_nodes = selected_trial.params["input_nodes"]
    print(f"[FLOW] 3/5 入力数を{selected_input_nodes}に固定して座標をベイズ最適化")
    coordinate_result = run_coordinate_bayesian_search(
        selected_input_nodes,
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        hidden_dims,
        dropout,
        settings,
        coordinate_settings,
        original_columns,
    )
    print("[FLOW] 4/5 探索未使用のMNIST公式テストデータで最終評価")
    final_evaluation = evaluate_fixed_mask(
        coordinate_result.columns,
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
        f"\n最終テスト精度: {final_evaluation.mean_test_accuracy * 100:.2f}% "
        f"± {final_evaluation.std_test_accuracy * 100:.2f}%"
    )
    print(f"推奨ピクセル数: {selected_input_nodes}")
    flat_indices = tuple(int(value) for value in coordinate_result.columns.tolist())
    coordinates = tuple(
        (index // config.CCD_SIZE, index % config.CCD_SIZE)
        for index in flat_indices
    )
    print(f"推奨ピクセル座標 (row, col): {coordinates}")
    print(f"config貼り付け用: MLP_PIXEL_INDICES = {flat_indices}")
    print("[FLOW] 5/5 config.py設定ガイドを保存")
    write_recommended_config(
        optimization_results_dir,
        run_dir,
        selected_input_nodes,
        flat_indices,
        coordinates,
        hidden_dims,
        dropout,
        coordinate_result.validation_accuracy,
        final_evaluation,
    )


def run_with_log(args):
    """最適化の全出力を専用resultsディレクトリへ同時保存する。"""
    results_dir = create_optimization_results_dir()
    log_path = results_dir / "execution_log.txt"
    exit_code = 0
    with tee_console_output(log_path) as resolved_log_path:
        started_at = datetime.now().astimezone()
        print(f"[LOG] 実行ログ: {resolved_log_path}")
        print(f"[LOG] 開始時刻: {started_at.isoformat(timespec='seconds')}")
        try:
            main(args, results_dir)
        except KeyboardInterrupt:
            exit_code = 130
            print("\n[ERROR] ユーザー操作により最適化が中断されました", file=sys.stderr)
            traceback.print_exc()
        except BaseException:
            exit_code = 1
            print("\n[ERROR] 最適化中に例外が発生しました", file=sys.stderr)
            traceback.print_exc()
        finally:
            finished_at = datetime.now().astimezone()
            elapsed = (finished_at - started_at).total_seconds()
            print(f"[LOG] 終了時刻: {finished_at.isoformat(timespec='seconds')}")
            print(f"[LOG] 実行時間: {elapsed:.1f}秒 / 終了コード: {exit_code}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_with_log(parse_args()))
