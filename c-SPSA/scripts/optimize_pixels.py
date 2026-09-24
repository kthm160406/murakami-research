"""学習済みc-SPSAモデルのMLP入力ピクセル数をsimモードで探索する。

``basic_cspsa.py`` とは独立して実行する後処理スクリプト。保存済みSLM位相と
シミュレーション用TMを使い、カメラ全画素からMLPへ接続する入力ノード数を
Optuna TPEで探索する。入力数の決定後は、頻度事前とBayesianRidge-UCBを使う
組合せベイズ最適化でCCD座標を探索する。探索に関する数値はすべて
``modules_basic/config.py`` で設定する。最後に未使用のMNIST公式テストデータで
固定座標を評価し、最終テスト精度、推奨ピクセル数、推奨座標を表示する。

引数なしでは、``classifier_final.pth`` と ``W_phase_final.pth`` の両方を含む
最新のsim実行結果を自動選択する。

TPの扱い
--------
既定では保存済みTPを固定し、一度だけ撮影した全CCD画素の特徴プールから候補を
評価する。この場合は ``basic_cspsa.py`` のsim結果ディレクトリが必要になる。

``--joint-tp`` を付けると、候補ごとにTPとMLPをc-SPSAで学習し直す。初期TPは
``config.INITIAL_PHASE_SEED`` から生成されるため全候補で共通になり、クラスタ
分割も一致する。このモードは過去の実行結果に一切依存せず、読み込むのは
透過行列とMNISTだけで、MLP構成は ``config.py`` から取る。結果ディレクトリを
引数に渡しても使用しない。

1候補あたりの撮影枚数が ``2 × 訓練枚数 × エポック数 + 検証枚数`` になるため、
探索規模は ``config.PIXEL_JOINT_TP_*`` の専用設定で別に指定する。
"""
from __future__ import annotations

import argparse
import dataclasses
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
from modules_basic.mask_evaluators import (
    CachedFeatureEvaluator,
    JointTpEvaluator,
    JointTpSettings,
)
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import (
    PixelSearchSettings,
    capture_feature_pool,
    run_tpe_search,
)


def parse_args():
    """結果ディレクトリとTPの扱いをコマンドラインから受け取る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help=(
            "basic_cspsa.py のsim結果ディレクトリ（省略時は最新）。"
            "--joint-tp では使用しません"
        ),
    )
    parser.add_argument(
        "--joint-tp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "候補ピクセルごとにTPを固定せずc-SPSAで学習し直す。"
            "省略時はconfig.PIXEL_JOINT_TPに従う"
        ),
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
    evaluation_method,
    input_nodes_selection,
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
候補の評価方法: {evaluation_method}
ピクセル数の採用基準: {input_nodes_selection}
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
basic_cspsa.pyはexecution_log.txtから次の値を自動的に読み取ります。

MLP_INPUT_PIXELS = {input_nodes}
MLP_PIXEL_INDICES = {flat_indices}

MLP_PIXEL_INDICESはCCD強度画像を1次元化したときのインデックスです。
index = row * CCD_SIZE + col の関係になっています。

simで再学習
-----------
MODE・入力数・座標はコマンドと最適化ログから自動設定されます。
TPとMLPは初期化され、c-SPSAとAdamで再学習されます。

uv run python c-SPSA\\scripts\\basic_cspsa.py --mode sim --pixel-optimization-results {optimization_argument}

実機で再学習
------------
実機PCで次を実行してください。

uv run python c-SPSA\\scripts\\basic_cspsa.py --mode real --pixel-optimization-results {optimization_argument}

注意事項
--------
・この座標は「使用した学習結果」に保存されたTPと、現在のTMに対して最適化されています。
・basic_cspsa.pyを再実行すると、推奨座標を固定してTPとMLPを最初から再学習します。
  そのため、ここに記録された後処理での最終精度と完全には一致しない場合があります。
・同じ条件でランダム座標と比較する場合は --random-pixel-coordinates を追加してください。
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


def build_feature_data(phase, optical):
    """固定位相とTMで学習・検証・最終テスト用の全CCD画素特徴を取得する。

    MNIST公式訓練データ内で探索用の学習セットと検証セットを重複なく分ける。
    MNIST公式テストデータはTPE探索に渡さず、採用ピクセル数の最終評価だけに使う。

    Args:
        phase (torch.Tensor): 固定する学習済みSLM位相。
        optical (~modules_basic.optics.OpticalSystem): 呼び出し側が管理する光学系。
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

    return (
        train_pool,
        train_labels,
        validation_pool,
        validation_labels,
        test_pool,
        test_labels,
    )


def build_joint_tp_data(settings):
    """TP共同学習モード用に、学習母集団と検証・テスト画像を切り分ける。

    候補ごとのc-SPSA学習は毎エポック訓練データを引き直す。そのため
    「学習に使われうる画像」と検証画像が重ならないよう、各クラスの末尾を
    検証用に取り置き、残りを学習の母集団としてTrainerへ渡す。
    最終テストにはMNIST公式テストデータを使い、探索中は参照しない。

    Args:
        settings (JointTpSettings): 候補学習の条件。

    Returns:
        tuple: ``(train_dataset, search_index_map, validation_images,
        validation_labels, test_images, test_labels)``
    """
    train_dataset, test_dataset = load_mnist()
    train_index_map = indices_by_class(train_dataset)
    test_index_map = indices_by_class(test_dataset)

    n_validation = settings.validation_size_per_class
    search_index_map = {}
    validation_indices = []
    for class_id in range(config.NUM_CLASSES):
        candidates = train_index_map[class_id]
        if len(candidates) < settings.train_size_per_class + n_validation:
            raise ValueError(
                f"クラス{class_id}のMNIST訓練枚数が不足しています: "
                f"必要={settings.train_size_per_class + n_validation}, "
                f"利用可能={len(candidates)}"
            )
        search_index_map[class_id] = candidates[:len(candidates) - n_validation]
        validation_indices.extend(candidates[len(candidates) - n_validation:])

    validation_images = torch.stack(
        [train_dataset[index][0] for index in validation_indices]
    )
    validation_labels = torch.tensor(
        [train_dataset[index][1] for index in validation_indices], dtype=torch.long
    )
    test_images, test_labels = subset_with_offset(
        test_dataset, test_index_map, 0, settings.test_size_per_class
    )

    n_pool = min(len(indices) for indices in search_index_map.values())
    print(
        f"[DATA] 候補学習の母集団: 1クラス{n_pool}枚から毎エポック"
        f"{settings.train_size_per_class}枚を再サンプリング"
    )
    print(
        f"[DATA] 検証{len(validation_labels)}枚は学習母集団と重複なし / "
        f"最終テスト{len(test_labels)}枚は探索未使用"
    )
    return (
        train_dataset,
        search_index_map,
        validation_images,
        validation_labels,
        test_images,
        test_labels,
    )


def main(args, optimization_results_dir):
    """ピクセル数・座標の探索を実行し、設定ガイドを保存する。"""
    # 最適化工程はTMを使うsimモード専用。実機を初期化する前に停止させる。
    if config.MODE != "sim":
        raise RuntimeError(
            "ピクセル数最適化はsimモード専用です。config.MODEを'sim'にしてください"
        )

    joint_tp = config.PIXEL_JOINT_TP if args.joint_tp is None else args.joint_tp
    print(f"[SETUP] 最適化結果保存先: {optimization_results_dir}")

    if joint_tp:
        # 候補ごとにTPを学習し直すため、過去の実行結果には一切依存しない。
        # 読み込むのは透過行列とMNISTだけで、MLP構成はconfig.pyから取る。
        if args.run_dir is not None:
            print(
                f"[SETUP] --joint-tp では学習結果を使わないため、指定された"
                f"{args.run_dir} は無視します"
            )
        run_dir = None
        hidden_dims = tuple(config.CLASSIFIER_HIDDEN_DIMS)
        dropout = float(config.CLASSIFIER_DROPOUT)
        # 座標の候補プールへ優先的に入れる座標は持たない。過去の実行で
        # 乱数により選ばれた座標を入れると、TP依存の代わりにその乱数への
        # 依存を持ち込むことになる。
        original_columns = ()
        print("[SETUP] 入力ファイル: 透過行列とMNISTのみ（学習結果は使用しません）")
    else:
        run_dir = find_run_dir(args.run_dir)
        print(f"[SETUP] 使用する学習結果: {run_dir}")
        checkpoint = torch.load(
            run_dir / "classifier_final.pth", map_location="cpu", weights_only=False
        )
        phase = torch.load(
            run_dir / "W_phase_final.pth", map_location=config.DEVICE,
            weights_only=True,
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

        hidden_dims = tuple(checkpoint["hidden_dims"])
        dropout = float(checkpoint["dropout"])
        original_columns = torch.cat([
            torch.as_tensor(pixels, dtype=torch.long)
            for pixels in checkpoint["class_pixels"]
        ]).unique()

    settings = PixelSearchSettings.from_config(joint_tp=joint_tp)
    coordinate_settings = CoordinateSearchSettings.from_config(joint_tp=joint_tp)

    joint_settings = None
    if joint_tp:
        joint_settings = JointTpSettings.from_config()
        joint_settings.validate()

        # 推奨入力数がクラス数を下回ると basic_cspsa.py 側のピクセル割り当てが
        # 通らず、せっかくの推奨値を本実験に使えない。
        if settings.min_input_nodes < config.NUM_CLASSES:
            print(
                f"[SETUP] 入力数の下限を{settings.min_input_nodes}から"
                f"{config.NUM_CLASSES}へ引き上げます"
                "（basic_cspsa.pyがクラス数未満の入力数を受け付けないため）"
            )
            settings = dataclasses.replace(
                settings, min_input_nodes=config.NUM_CLASSES
            )


    settings.validate(config.CCD_SIZE ** 2)
    print(
        f"[SETUP] 数探索: {settings.min_input_nodes}～{settings.max_input_nodes}px  "
        f"TPE={settings.n_trials}試行  目標精度={settings.accuracy_threshold * 100:.2f}%"
    )
    print(
        f"[SETUP] 座標探索: frequency={coordinate_settings.frequency_masks}  "
        f"候補座標={coordinate_settings.candidate_pool_size}  "
        f"BO={coordinate_settings.bo_initial_masks}+{coordinate_settings.bo_trials}"
    )
    print(f"[SETUP] MLP構成: hidden_dims={hidden_dims}  dropout={dropout}")

    coordinate_evaluations = (
        coordinate_settings.frequency_masks
        + coordinate_settings.bo_initial_masks
        + coordinate_settings.bo_trials
    )
    planned_evaluations = (
        settings.n_trials * len(settings.mask_seeds)
        + coordinate_evaluations
        + len(settings.mask_seeds)
    )
    print(
        f"[SETUP] 候補評価回数（同一マスクの再利用前）: {planned_evaluations}回 = "
        f"TPE {settings.n_trials * len(settings.mask_seeds)} + "
        f"座標 {coordinate_evaluations} + 最終 {len(settings.mask_seeds)}"
    )
    if joint_tp:
        shots_per_mask = joint_settings.shots_per_mask()
        print(
            f"[SETUP] TP共同学習: 1候補{shots_per_mask}撮影  "
            f"合計{planned_evaluations * shots_per_mask}撮影"
        )

    optical = OpticalSystem()
    try:
        if joint_tp:
            print("[FLOW] 1/5 候補学習用のMNIST分割を準備（保存済みTPは使いません）")
            (
                train_dataset,
                search_index_map,
                validation_images,
                validation_labels,
                test_images,
                test_labels,
            ) = build_joint_tp_data(joint_settings)
            evaluator = JointTpEvaluator(
                optical,
                train_dataset,
                search_index_map,
                validation_images,
                validation_labels,
                test_images,
                test_labels,
                hidden_dims,
                dropout,
                joint_settings,
                planned_evaluations=planned_evaluations,
            )
        else:
            print("[FLOW] 1/5 学習済みTPとTMから学習・検証・最終テスト特徴を取得")
            (
                train_pool,
                train_labels,
                validation_pool,
                validation_labels,
                test_pool,
                test_labels,
            ) = build_feature_data(phase, optical)
            evaluator = CachedFeatureEvaluator(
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
        print(f"[SETUP] 候補の評価方法: {evaluator.describe()}")

        print("[FLOW] 2/5 TPE代理モデルで入力ピクセル数を探索")
        _, selected_trial, threshold_met = run_tpe_search(evaluator, settings)

        selected_input_nodes = selected_trial.params["input_nodes"]
        selected_accuracy = selected_trial.user_attrs["mean_validation_accuracy"]
        threshold_percent = settings.accuracy_threshold * 100
        if threshold_met:
            selection_note = f"目標精度{threshold_percent:.1f}%を満たす最小の入力数"
        else:
            # 目標未達のときTPEは「最小の入力数」ではなく「最高精度の入力数」を
            # 返す。基準が変わったことを伝えないと結果を読み違える。
            selection_note = (
                f"目標精度{threshold_percent:.1f}%に到達した候補がないため、"
                "最高検証精度の入力数を採用"
            )
            print(
                f"[WARN] {selection_note}。"
                "入力数の最小化は行われていません。"
                "目標精度が高すぎないか、学習エポック数が足りているかを"
                "確認してください"
            )
        print(
            f"[TPE] 採用: N_in={selected_input_nodes}  "
            f"検証精度={selected_accuracy * 100:.2f}%  ({selection_note})"
        )
        print(f"[FLOW] 3/5 入力数を{selected_input_nodes}に固定して座標をベイズ最適化")
        coordinate_result = run_coordinate_bayesian_search(
            selected_input_nodes,
            evaluator,
            coordinate_settings,
            original_columns,
        )
        print("[FLOW] 4/5 探索未使用のMNIST公式テストデータで最終評価")
        final_evaluation = evaluate_fixed_mask(
            coordinate_result.columns, evaluator, settings
        )
    finally:
        optical.close()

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
        run_dir if run_dir is not None else "なし（透過行列とconfig.pyのみ）",
        selected_input_nodes,
        flat_indices,
        coordinates,
        hidden_dims,
        dropout,
        coordinate_result.validation_accuracy,
        final_evaluation,
        evaluator.describe(),
        selection_note,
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
