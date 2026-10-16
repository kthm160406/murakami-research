"""新しい探索スクリプトのテストで共有する、小さなsim設定。

SLM = CCD = 8 px、2クラス、合成MNIST、ランダムTMで、1回の学習を
CPUで0.1秒程度に収める。精度そのものは検証しない。
"""
from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

import torch

from modules_basic import config

SLM_SIZE = 8
NUM_CLASSES = 2


class FakeMnist:
    """MNISTの代わりに使う小さな合成データセット（ラベルで明るさが違う乱数画像）。"""

    def __init__(self, n_per_class, seed):
        generator = torch.Generator().manual_seed(seed)
        self.labels = [c for c in range(NUM_CLASSES) for _ in range(n_per_class)]
        images = torch.rand(len(self.labels), 1, SLM_SIZE, SLM_SIZE, generator=generator)
        offsets = torch.tensor(self.labels, dtype=torch.float32)
        self.images = (images + 0.3 * offsets[:, None, None, None]) * math.pi

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def fake_load_mnist():
    """``load_mnist`` の差し替え。訓練16枚/クラス、テスト8枚/クラス。"""
    return FakeMnist(16, seed=1), FakeMnist(8, seed=2)


@contextmanager
def small_sim(root: Path, *script_modules, **overrides):
    """config を小さなsim設定へ差し替え、各スクリプトの ``load_mnist`` も差し替える。"""
    (root / "tm").mkdir(parents=True, exist_ok=True)
    values = {
        "MODE": "sim",
        "DEVICE": torch.device("cpu"),
        "RESULTS_ROOT": root / "results",
        "TM_DIR": root / "tm",
        "ALLOW_RANDOM_TM": True,
        "SLM_SIZE": SLM_SIZE,
        "CCD_SIZE": SLM_SIZE,
        "NUM_CLASSES": NUM_CLASSES,
        "NUM_CLUSTERS": 2,
        "TRAIN_SIZE_PER_CLASS": 4,
        "TEST_SIZE_PER_CLASS": 4,
        "BATCH_SIZE": 4,
        "EPOCHS": 1,
        "INITIAL_PHASE_SEED": 321,
        "CLUSTER_KMEANS_SEED": 654,
        "MLP_INPUT_PIXELS": 4,
        "MLP_PIXEL_INDICES": None,
        "PIXEL_SELECTION_SEED": None,
        "CLASSIFIER_HIDDEN_DIMS": (4,),
        "CLASSIFIER_DROPOUT": 0.0,
        "PIXEL_JOINT_TP_EPOCHS": 1,
        "PIXEL_JOINT_TP_TRAIN_SIZE_PER_CLASS": 4,
        "PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS": 4,
        "PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS": 4,
        "PIXEL_JOINT_TP_BATCH_SIZE": 4,
        "PIXEL_JOINT_TP_EVAL_BATCH_SIZE": 4,
        **overrides,
    }
    with ExitStack() as stack:
        for name, value in values.items():
            stack.enter_context(mock.patch.object(config, name, value))
        for module in script_modules:
            stack.enter_context(mock.patch.object(module, "load_mnist", fake_load_mnist))
        stack.enter_context(mock.patch("modules_basic.trainer.visualize.save_pixel_selection"))
        yield
