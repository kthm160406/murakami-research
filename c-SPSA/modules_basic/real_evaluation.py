"""保存済みSLM位相を固定した実機撮影とMLP再学習。

シミュレーションで学習・座標最適化したTPを実機SLMへ表示し、固定された
CCD座標の強度だけを使ってMLPを校正する。TPにはc-SPSA更新を行わない。
学習、early stopping用検証、最終テストのデータは互いに分離する。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import config
from .classifier import MLPClassifier
from .pixel_optimization import evaluate_candidate, train_candidate


@dataclass(frozen=True)
class RealEvaluationSettings:
    """実機評価に使用するデータ数とMLP学習条件。"""

    train_size_per_class: int
    validation_size_per_class: int
    test_size_per_class: int
    capture_batch_size: int
    epochs: int
    early_stopping_patience: int
    mlp_batch_size: int
    model_seed: int

    @classmethod
    def from_config(cls):
        """config.pyから現在の実機評価設定を作る。"""
        return cls(
            train_size_per_class=config.REAL_EVAL_TRAIN_SIZE_PER_CLASS,
            validation_size_per_class=config.REAL_EVAL_VALIDATION_SIZE_PER_CLASS,
            test_size_per_class=config.REAL_EVAL_TEST_SIZE_PER_CLASS,
            capture_batch_size=config.REAL_EVAL_CAPTURE_BATCH_SIZE,
            epochs=config.REAL_EVAL_MLP_EPOCHS,
            early_stopping_patience=config.REAL_EVAL_EARLY_STOPPING_PATIENCE,
            mlp_batch_size=config.REAL_EVAL_MLP_BATCH_SIZE,
            model_seed=config.REAL_EVAL_MODEL_SEED,
        )

    def validate(self):
        """設定値が正の整数であることを確認する。"""
        values = {
            "REAL_EVAL_TRAIN_SIZE_PER_CLASS": self.train_size_per_class,
            "REAL_EVAL_VALIDATION_SIZE_PER_CLASS": self.validation_size_per_class,
            "REAL_EVAL_TEST_SIZE_PER_CLASS": self.test_size_per_class,
            "REAL_EVAL_CAPTURE_BATCH_SIZE": self.capture_batch_size,
            "REAL_EVAL_MLP_EPOCHS": self.epochs,
            "REAL_EVAL_EARLY_STOPPING_PATIENCE": self.early_stopping_patience,
            "REAL_EVAL_MLP_BATCH_SIZE": self.mlp_batch_size,
        }
        for name, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name}は1以上の整数にしてください: {value}")


def subset_with_offset(dataset, index_map, start, n_per_class):
    """各クラスの指定オフセットから重複しない画像を取り出す。"""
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


def selected_columns(class_pixels):
    """内部のクラス別リストをMLP入力順のCPUインデックスへ連結する。"""
    return torch.cat([pixels.detach().cpu() for pixels in class_pixels])


def train_real_classifier(
    train_features,
    train_labels,
    validation_features,
    validation_labels,
    test_features,
    test_labels,
    hidden_dims,
    dropout,
    settings,
):
    """実機撮影済み特徴でMLPを学習し、未使用テストデータを評価する。

    Returns:
        tuple: ``(model, validation_accuracy, test_accuracy, predictions, matrix)``。
    """
    validation_accuracy, best_state_dict = train_candidate(
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        hidden_dims,
        dropout,
        settings.epochs,
        settings.early_stopping_patience,
        settings.mlp_batch_size,
        settings.model_seed,
        verbose=True,
    )
    model = MLPClassifier(
        train_features.shape[1], hidden_dims=hidden_dims, dropout=dropout
    ).to(config.DEVICE)
    model.load_state_dict(best_state_dict)
    test_accuracy = evaluate_candidate(
        model, test_features, test_labels, batch_size=settings.mlp_batch_size
    )
    model.eval()
    with torch.no_grad():
        predictions = model(test_features.to(config.DEVICE)).argmax(dim=1).cpu()

    true_labels = test_labels.cpu().numpy()
    predicted_labels = predictions.numpy()
    matrix = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=int)
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        matrix[true_label, predicted_label] += 1
    return model, validation_accuracy, test_accuracy, predictions, matrix
