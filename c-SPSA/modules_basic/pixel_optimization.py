"""学習済み光学モデルに対するMLP入力ピクセル数の探索。

``basic_cspsa.py`` が保存した位相 ``W_phase_final.pth`` を固定し、カメラ全画素から
MLPへ接続する入力ノード数 :math:`N_{in}` をOptuna TPEで探索する。
光学位相の再学習は行わない。

探索の考え方
------------
学習済みMLPの第1層は入力次元が固定されているため、60入力で学習した重みを
そのまま20入力のMLPとして使うことはできない。そこで、候補数ごとに次を行う。

1. カメラ全画素から :math:`N_{in}` 個を一様ランダムに選ぶ
2. 固定済み位相で取得した強度特徴を使い、MLPだけを学習し直す
3. 同じ :math:`N_{in}` に対し、configで指定した複数マスクの平均精度を求める
4. 平均検証精度が目標値以上なら、:math:`N_{in}` を目的値として最小化する

これは富岡博士論文5.2節の接続ノード数探索を基本版へ移した構成である。同節では
光学層と電子層を候補ごとにend-to-end再学習するが、本モジュールは学習済みモデルへ
後処理として適用するため、学習済みSLM位相から特徴プールを一度取得し、
MLPだけを候補入力次元ごとに作り直す。

実行モード
----------
この最適化工程は透過行列を使う ``sim`` モード専用である。固定位相とTMで訓練・検証
画像の全CCD画素強度を一度計算し、そのメモリ上の特徴に対してTPE探索を行う。
``real`` モードでは実行しない。
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .classifier import MLPClassifier
from .optics import quantize_phase


@dataclass(frozen=True)
class PixelSearchSettings:
    """ピクセル数探索の設定。

    探索範囲、TPE試行数、マスクの乱数シード、目標精度、MLP学習条件、
    ペナルティを保持する。値は :meth:`from_config` で設定ファイルから読み込む。
    """

    min_input_nodes: int
    max_input_nodes: int
    n_trials: int
    accuracy_threshold: float
    mask_seeds: tuple[int, ...]
    epochs: int
    early_stopping_patience: int
    batch_size: int
    sampler_seed: int
    penalty: int

    @classmethod
    def from_config(cls):
        """探索関連の全数値を :mod:`modules_basic.config` から読み込む。"""
        return cls(
            min_input_nodes=config.PIXEL_SEARCH_MIN_INPUT_NODES,
            max_input_nodes=config.PIXEL_SEARCH_MAX_INPUT_NODES,
            n_trials=config.PIXEL_SEARCH_TRIALS,
            accuracy_threshold=config.PIXEL_SEARCH_ACCURACY_THRESHOLD,
            mask_seeds=tuple(config.PIXEL_SEARCH_MASK_SEEDS),
            epochs=config.PIXEL_SEARCH_EPOCHS,
            early_stopping_patience=config.PIXEL_SEARCH_EARLY_STOPPING_PATIENCE,
            batch_size=config.PIXEL_SEARCH_BATCH_SIZE,
            sampler_seed=config.PIXEL_SEARCH_SAMPLER_SEED,
            penalty=config.PIXEL_SEARCH_PENALTY,
        )

    def validate(self, available_pixels):
        """設定値とカメラ画素数の整合性を検査する。"""
        if self.min_input_nodes < 1:
            raise ValueError("min_input_nodes は1以上にしてください")
        if self.max_input_nodes < self.min_input_nodes:
            raise ValueError("探索上限は探索下限以上にしてください")
        if self.max_input_nodes > available_pixels:
            raise ValueError(
                "探索上限がカメラ画素数を超えています: "
                f"上限={self.max_input_nodes}, 全画素={available_pixels}"
            )
        positive = (
            self.n_trials,
            self.epochs,
            self.early_stopping_patience,
        )
        if any(value < 1 for value in positive):
            raise ValueError("試行回数、反復回数、epoch、patience は1以上にしてください")
        if not self.mask_seeds:
            raise ValueError("マスク用の乱数シードを1つ以上設定してください")
        if self.batch_size < 2:
            raise ValueError("BatchNormを使うため batch_size は2以上にしてください")
        if not 0.0 <= self.accuracy_threshold <= 1.0:
            raise ValueError("accuracy_threshold は0以上1以下にしてください")
        if self.penalty <= self.max_input_nodes:
            raise ValueError("penalty は探索上限より大きくしてください")


def seed_everything(seed):
    """Python、NumPy、PyTorchの乱数を固定する。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subset_columns(available_pixels, input_nodes, seed):
    """カメラ全画素から一様ランダムな二値マスクを作る。

    同じ ``seed`` なら、少ないピクセル数の集合は多いピクセル数の集合に含まれる。
    これにより候補数間の差にピクセル抽選のばらつきが混ざりにくくなる。

    Args:
        available_pixels (int): カメラの全画素数。
        input_nodes (int): アクティブにする画素数 :math:`N_{in}`。
        seed (int): 部分集合を決める乱数シード。

    Returns:
        torch.Tensor: 選択されたCCD画素インデックス。
    """
    if not 1 <= input_nodes <= available_pixels:
        raise ValueError(
            f"input_nodes は1～{available_pixels}にしてください: {input_nodes}"
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randperm(available_pixels, generator=generator)[:input_nodes].sort().values


def capture_feature_pool(optical, images, phase, batch_size):
    """固定位相で撮影し、カメラ全画素の強度をCPUへ回収する。

    Args:
        optical (~modules_basic.optics.OpticalSystem): 実機またはシミュレーション光学系。
        images (torch.Tensor): MNIST位相画像 ``(N, 1, SLM_SIZE, SLM_SIZE)``。
        phase (torch.Tensor): 学習済みSLM位相 ``(SLM_SIZE, SLM_SIZE)``。
        batch_size (int): 1回に光学系へ渡す画像数。

    Returns:
        torch.Tensor: CPU上の全画素特徴 ``(N, CCD_SIZE**2)``。
    """
    if batch_size < 1:
        raise ValueError("capture batch_size は1以上にしてください")

    quantized_phase = quantize_phase(phase.to(config.DEVICE))
    features = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size].to(config.DEVICE)
            phi = batch.squeeze(1) + quantized_phase
            intensity = optical.capture(phi)
            features.append(intensity.reshape(len(batch), -1).cpu())
    return torch.cat(features, dim=0)


def train_candidate(
    train_features,
    train_labels,
    validation_features,
    validation_labels,
    hidden_dims,
    dropout,
    epochs,
    early_stopping_patience,
    batch_size,
    seed,
    verbose=False,
):
    """1つのピクセル部分集合に対してMLPを学習・検証する。

    Returns:
        tuple[float, dict[str, torch.Tensor]]: 検証精度とCPU上のstate_dict。
    """
    if len(train_features) < 2:
        raise ValueError("BatchNormを学習するため訓練サンプルが2件以上必要です")

    seed_everything(seed)
    model = MLPClassifier(
        train_features.shape[1], hidden_dims=hidden_dims, dropout=dropout
    ).to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.CLASSIFIER_LR)
    criterion = torch.nn.CrossEntropyLoss()

    dataset = TensorDataset(train_features.cpu(), train_labels.cpu())
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    effective_batch_size = min(batch_size, len(dataset))
    drop_last = len(dataset) % effective_batch_size == 1
    loader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        drop_last=drop_last,
        generator=generator,
    )

    best_accuracy = -1.0
    best_state_dict = None
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(config.DEVICE)
            batch_labels = batch_labels.to(config.DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch_labels)
            sample_count += len(batch_labels)

        accuracy = evaluate_candidate(
            model, validation_features, validation_labels, batch_size=batch_size
        )
        if verbose:
            mean_loss = loss_sum / max(sample_count, 1)
            print(
                f"[TRAIN] MLP Epoch {epoch}: loss={mean_loss:.4f}  "
                f"val={accuracy * 100:.2f}%"
            )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state_dict = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                if verbose:
                    print(
                        f"[TRAIN] early stopping: {early_stopping_patience} epoch "
                        "連続で検証精度が改善しませんでした"
                    )
                break

    return best_accuracy, best_state_dict


def evaluate_candidate(model, features, labels, batch_size=256):
    """特徴行列上でMLPの正解率（0～1）を返す。"""
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch_features = features[start:start + batch_size].to(config.DEVICE)
            batch_labels = labels[start:start + batch_size].to(config.DEVICE)
            predictions = model(batch_features).argmax(dim=1)
            correct += (predictions == batch_labels).sum().item()
    return correct / len(labels)


def evaluate_selected_input_nodes(
    input_nodes,
    train_pool,
    train_labels,
    validation_pool,
    validation_labels,
    test_pool,
    test_labels,
    hidden_dims,
    dropout,
    settings,
):
    """採用ピクセル数を探索未使用のテストデータで最終評価する。

    TPEの目的関数と同じマスクシードごとにMLPを学習し直す。学習中の
    early stoppingには検証データだけを使い、テストデータは最良重みが
    決まった後の精度計算にのみ使用する。

    Args:
        input_nodes (int): TPEが採用したMLP入力ピクセル数。
        train_pool (torch.Tensor): 探索用学習特徴。
        train_labels (torch.Tensor): 探索用学習ラベル。
        validation_pool (torch.Tensor): early stopping用検証特徴。
        validation_labels (torch.Tensor): 検証ラベル。
        test_pool (torch.Tensor): 探索中に使用していない最終テスト特徴。
        test_labels (torch.Tensor): 最終テストラベル。
        hidden_dims (tuple[int, ...]): MLPの隠れ層構成。
        dropout (float): MLPのDropout率。
        settings (PixelSearchSettings): 探索・学習設定。

    Returns:
        tuple[float, float, list[float]]: マスク間の平均テスト精度、標準偏差、
        および各マスクのテスト精度。精度の値域は0～1。
    """
    available_pixels = train_pool.shape[1]
    if validation_pool.shape[1] != available_pixels or test_pool.shape[1] != available_pixels:
        raise ValueError("学習・検証・テスト特徴のCCD画素数が一致しません")
    settings.validate(available_pixels)

    test_accuracies = []
    for seed in settings.mask_seeds:
        columns = subset_columns(available_pixels, input_nodes, seed)
        _, best_state_dict = train_candidate(
            train_pool[:, columns],
            train_labels,
            validation_pool[:, columns],
            validation_labels,
            hidden_dims,
            dropout,
            settings.epochs,
            settings.early_stopping_patience,
            settings.batch_size,
            seed,
        )
        model = MLPClassifier(
            input_nodes, hidden_dims=hidden_dims, dropout=dropout
        ).to(config.DEVICE)
        model.load_state_dict(best_state_dict)
        accuracy = evaluate_candidate(
            model,
            test_pool[:, columns],
            test_labels,
            batch_size=settings.batch_size,
        )
        test_accuracies.append(accuracy)

    return (
        float(np.mean(test_accuracies)),
        float(np.std(test_accuracies)),
        test_accuracies,
    )


def run_tpe_search(
    train_pool,
    train_labels,
    validation_pool,
    validation_labels,
    hidden_dims,
    dropout,
    settings,
):
    """Optuna TPEで目標精度を満たす最小ピクセル数を探索する。

    目標未達の試行には、博士論文5.2節と同じく定数ペナルティ ``P=99999`` を与える。

    Returns:
        tuple[optuna.study.Study, optuna.trial.FrozenTrial, bool]: Study、採用試行、
        および目標精度を達成したかどうか。
    """
    if config.MODE != "sim":
        raise RuntimeError("ピクセル数最適化はsimモード専用です")

    try:
        import optuna
        from optuna.samplers import TPESampler
    except ImportError as exc:
        raise RuntimeError(
            "Optunaが必要です。リポジトリルートで `uv sync` を実行してください"
        ) from exc

    available_pixels = train_pool.shape[1]
    settings.validate(available_pixels)
    repeat_seeds = settings.mask_seeds

    def objective(trial):
        input_nodes = trial.suggest_int(
            "input_nodes",
            settings.min_input_nodes,
            settings.max_input_nodes,
        )
        accuracies = []
        for seed in repeat_seeds:
            columns = subset_columns(available_pixels, input_nodes, seed)
            accuracy, _ = train_candidate(
                train_pool[:, columns],
                train_labels,
                validation_pool[:, columns],
                validation_labels,
                hidden_dims,
                dropout,
                settings.epochs,
                settings.early_stopping_patience,
                settings.batch_size,
                seed,
            )
            accuracies.append(accuracy)

        mean_accuracy = float(np.mean(accuracies))
        std_accuracy = float(np.std(accuracies))
        trial.set_user_attr("mean_validation_accuracy", mean_accuracy)
        trial.set_user_attr("std_validation_accuracy", std_accuracy)
        trial.set_user_attr("repeat_accuracies", accuracies)
        print(
            f"[TPE] Trial {trial.number}: N_in={input_nodes}, "
            f"val={mean_accuracy * 100:.2f}% "
            f"± {std_accuracy * 100:.2f}%"
        )

        if mean_accuracy >= settings.accuracy_threshold:
            return float(input_nodes)
        return float(settings.penalty)

    sampler = TPESampler(seed=settings.sampler_seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=settings.n_trials)

    completed = [trial for trial in study.trials if trial.value is not None]
    feasible = [
        trial for trial in completed
        if trial.user_attrs["mean_validation_accuracy"] >= settings.accuracy_threshold
    ]
    if feasible:
        selected_trial = min(
            feasible,
            key=lambda trial: (
                trial.params["input_nodes"],
                -trial.user_attrs["mean_validation_accuracy"],
            ),
        )
        threshold_met = True
    else:
        selected_trial = max(
            completed,
            key=lambda trial: (
                trial.user_attrs["mean_validation_accuracy"],
                -trial.params["input_nodes"],
            ),
        )
        threshold_met = False
    return study, selected_trial, threshold_met
