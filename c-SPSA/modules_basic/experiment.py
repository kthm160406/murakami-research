"""1回分のc-SPSA学習・テスト評価・成果物保存。

``basic_cspsa.py``（1回だけ実行）と ``compare_pixel_coordinates.py``
（条件を変えて何回も実行）の両方がこの関数を呼ぶ。学習の中身が2箇所に
分かれていると、比較実験と単発実行で条件がずれても気づけないため、
1つの実装に集約している。

光学系とデータセットは呼び出し側が用意して渡す。比較実験では透過行列の
読み込み（約2GB）とMNISTの走査を1回で済ませ、全試行で使い回すため。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import config, inspection, visualize
from .trainer import Trainer


@dataclass(frozen=True)
class ExperimentResult:
    """1回の学習・評価の結果。

    Attributes:
        results_dir (pathlib.Path): 成果物の保存先。
        test_accuracy (float): テスト精度 [%]。
        best_train_accuracy (float): エポック単位の訓練精度の最大値 [%]。
        class_accuracies (tuple[float, ...]): クラスごとの正解率 [%]。
        confusion (numpy.ndarray): 行=実際のクラス、列=予測クラスの枚数。
        input_pixels (int): MLPへ入力したCCD画素数。
        cluster_partition_id (str): クラスタ分割の識別子。条件を揃えた比較で
            この値が一致していれば、SLM画素の所属まで同じと確認できる。
        initial_phase_seed (int or None): 初期TPのシード。
        elapsed_seconds (float): 学習開始から保存完了までの秒数。途中経過から
            再開したときは、再開してからの秒数。
        resumed_from_epoch (int or None): 途中経過から再開したとき、再開時点で
            済んでいたエポック数。最初から学習したなら ``None``。
    """

    results_dir: Path
    test_accuracy: float
    best_train_accuracy: float
    class_accuracies: tuple[float, ...]
    confusion: np.ndarray
    input_pixels: int
    cluster_partition_id: str
    initial_phase_seed: int | None
    elapsed_seconds: float
    resumed_from_epoch: int | None = None


def confusion_matrix(true_labels, pred_labels):
    """行=実際のクラス、列=予測クラス の混同行列（枚数）を作る。"""
    n = config.NUM_CLASSES
    matrix = np.zeros((n, n), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        matrix[t, p] += 1
    return matrix


def class_accuracies_from(matrix):
    """混同行列からクラスごとの正解率 [%] を取り出す。"""
    accuracies = []
    for class_id in range(config.NUM_CLASSES):
        total = matrix[class_id].sum()
        correct = matrix[class_id, class_id]
        accuracies.append(100 * correct / total if total > 0 else 0.0)
    return tuple(accuracies)


def print_class_report(matrix):
    """クラスごとの「テスト枚数・正解数・正解率」を表としてコンソールに表示する。"""
    print("[EVAL] クラス別の識別結果:")
    for class_id in range(config.NUM_CLASSES):
        total = matrix[class_id].sum()
        correct = matrix[class_id, class_id]
        rate = 100 * correct / total if total > 0 else 0.0
        print(f"       クラス {class_id}: テスト {total}枚中 {correct}枚正解 ({rate:.1f}%)")


def run_training_experiment(optical, train_dataset, train_index_map,
                            test_images, test_labels, *, save_outputs=True,
                            initial_phase_seed=None, checkpoint_path=None):
    """TPとMLPを最初から学習し、テスト評価と成果物保存まで行う。

    TPは ``initial_phase_seed``（省略時は
    :data:`~modules_basic.config.INITIAL_PHASE_SEED`）から初期化して
    c-SPSAで更新し、MLPはAdamで同時に学習する。どちらも固定しない。
    入力CCD座標は :data:`~modules_basic.config.MLP_PIXEL_INDICES` が
    ``None`` ならランダム、値が入っていればその固定座標を使う。

    Args:
        optical (~modules_basic.optics.OpticalSystem): 光学系。
        train_dataset: MNIST訓練セット。
        train_index_map (dict[int, list[int]]): クラス別インデックス。
        test_images (torch.Tensor): テスト画像。
        test_labels (torch.Tensor): テストラベル。
        save_outputs (bool): ``False`` なら図とチェックポイントを保存しない。
        initial_phase_seed (int, optional): 初期TPのシード。試行ごとに初期TPを
            変える比較実験で使う。
        checkpoint_path (pathlib.Path, optional): 学習の途中経過の保存先。
            エポックごとに保存し、ファイルがあればその続きから学習する
            （:meth:`Trainer.run <modules_basic.trainer.Trainer.run>`）。
            学習が終わったあと評価中に止まった場合も、学習をやり直さずに評価から再開できる。

    Returns:
        ExperimentResult: テスト精度、クラス別精度、クラスタ分割IDなど。
    """
    started = time.perf_counter()

    if initial_phase_seed is None:
        initial_phase_seed = config.INITIAL_PHASE_SEED
    trainer = Trainer(optical, train_dataset, train_index_map,
                      initial_phase_seed=initial_phase_seed,
                      save_figures=save_outputs)
    trainer.run(config.EPOCHS, checkpoint_path=checkpoint_path)
    print(f"\n[TRAIN] 学習完了: 訓練ベスト精度 {trainer.best_accuracy:.2f}%")

    print(f"\n[EVAL] テストデータ {len(test_labels)}枚で評価します")
    # 実機では1回にMATLABへ送る枚数に時間とメモリの制約があるため、分けて撮影する。
    predictions = []
    intensities = []
    batch = config.PIXEL_JOINT_TP_EVAL_BATCH_SIZE
    for start in range(0, len(test_labels), batch):
        batch_predictions, batch_intensity = trainer.predict_with_intensity(
            test_images[start:start + batch])
        predictions.append(batch_predictions)
        intensities.append(batch_intensity.cpu())
    predictions = torch.cat(predictions)
    test_intensity = torch.cat(intensities)
    accuracy = 100 * (predictions == test_labels).float().mean().item()
    print(f"[EVAL] テスト精度: {accuracy:.2f}%  "
          f"(訓練ベスト: {trainer.best_accuracy:.2f}%)")

    matrix = confusion_matrix(test_labels.cpu().numpy(), predictions.cpu().numpy())
    print_class_report(matrix)

    input_pixels = sum(len(pixels) for pixels in trainer.class_pixels)
    if save_outputs:
        visualize.save_training_curves(trainer.loss_log, trainer.accuracy_log)
        visualize.save_confusion_matrix(matrix)
        visualize.save_class_intensity_distributions(
            test_intensity, test_labels, trainer.class_pixels,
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
            "input_dim": input_pixels,
            "hidden_dims": trainer.classifier.hidden_dims,
            "dropout": trainer.classifier.dropout,
            "num_classes": config.NUM_CLASSES,
            "class_pixels": [pixels.detach().cpu() for pixels in trainer.class_pixels],
            "initial_phase_seed": trainer.initial_phase_seed,
            "cluster_kmeans_seed": config.CLUSTER_KMEANS_SEED,
            "cluster_partition_id": trainer.cluster_partition_id,
            "mode": config.MODE,
            "slm_size": config.SLM_SIZE,
            "ccd_size": config.CCD_SIZE,
        }, classifier_path)
        print(f"[SAVE] {classifier_path}")

        # 位相パターンの統計表示＋図（虹色・グレースケール両方）を同時に出力
        inspection.report_phase(trainer.W, name="W_phase_final", source=phase_path)

    return ExperimentResult(
        results_dir=config.RESULTS_DIR,
        test_accuracy=accuracy,
        best_train_accuracy=trainer.best_accuracy,
        class_accuracies=class_accuracies_from(matrix),
        confusion=matrix,
        input_pixels=input_pixels,
        cluster_partition_id=trainer.cluster_partition_id,
        initial_phase_seed=trainer.initial_phase_seed,
        elapsed_seconds=time.perf_counter() - started,
        resumed_from_epoch=trainer.resumed_from_epoch,
    )
