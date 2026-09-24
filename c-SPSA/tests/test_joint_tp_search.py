"""TPを固定しないピクセル最適化（--joint-tp）の内部テスト。

MATLABもGPUも使わず、小さなsim設定（SLM=CCD=8px、2クラス）で探索を
最後まで通す。実行時間を抑えるため候補評価回数は最小にしてあり、
精度そのものではなく次の3点を検証する。

* 候補ごとにTPを学習し直しても、初期TPとクラスタ分割が全候補で共通になること
* 同じマスク・同じシードなら評価値が再現すること
* 探索が推奨ピクセル数と座標を出力し、``basic_cspsa.py`` が読める形で
  保存されること（TP固定の既存経路も引き続き通ること）
"""
from __future__ import annotations

import math
import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from modules_basic import config  # noqa: E402
from modules_basic.mask_evaluators import JointTpEvaluator, JointTpSettings  # noqa: E402
from modules_basic.optics import OpticalSystem  # noqa: E402

import optimize_pixels  # noqa: E402

SLM_SIZE = 8
NUM_CLASSES = 2


class FakeMnist:
    """MNISTの代わりに使う小さな合成データセット。

    :func:`~modules_basic.datasets.indices_by_class` はデータセット全件を
    走査しながら ``transform`` を適用するため、本物のMNISTを使うとテスト1件に
    数十秒かかる。ここではラベルに応じた明るさの差を持つ乱数画像を返す。
    精度そのものは検証対象ではないので、学習可能である必要はない。
    """

    def __init__(self, n_per_class, seed):
        generator = torch.Generator().manual_seed(seed)
        n_total = n_per_class * NUM_CLASSES
        self.labels = [
            class_id for class_id in range(NUM_CLASSES)
            for _ in range(n_per_class)
        ]
        images = torch.rand(
            n_total, 1, SLM_SIZE, SLM_SIZE, generator=generator
        )
        offsets = torch.tensor(self.labels, dtype=torch.float32)
        self.images = (images + 0.3 * offsets[:, None, None, None]) * math.pi

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def fake_load_mnist():
    """``load_mnist`` の差し替え。訓練40枚/クラス、テスト20枚/クラス。"""
    return FakeMnist(40, seed=1), FakeMnist(20, seed=2)


@contextmanager
def patched_sim_config(results_root: Path, tm_dir: Path):
    """CPUで数十秒に収まる小さなsim設定へ一時的に差し替える。

    ``TM_DIR`` を空ディレクトリに向けることで、実測TMではなく
    ``SLM_SIZE**2`` 正方のランダムTMが生成される。
    """
    values = {
        "MODE": "sim",
        "DEVICE": torch.device("cpu"),
        "RESULTS_ROOT": results_root,
        "TM_DIR": tm_dir,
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
        # 入力数探索
        "PIXEL_SEARCH_MIN_INPUT_NODES": 1,
        "PIXEL_SEARCH_MAX_INPUT_NODES": 6,
        "PIXEL_SEARCH_ACCURACY_THRESHOLD": 0.0,
        "PIXEL_SEARCH_TRIALS": 2,
        "PIXEL_SEARCH_MASK_SEEDS": (100, ),
        "PIXEL_SEARCH_EPOCHS": 2,
        "PIXEL_SEARCH_EARLY_STOPPING_PATIENCE": 1,
        "PIXEL_SEARCH_BATCH_SIZE": 4,
        "PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS": 8,
        "PIXEL_SEARCH_VALIDATION_SIZE_PER_CLASS": 4,
        "PIXEL_SEARCH_TEST_SIZE_PER_CLASS": 4,
        "PIXEL_SEARCH_CAPTURE_BATCH_SIZE": 4,
        # 座標探索
        "PIXEL_COORD_FREQUENCY_MASKS": 2,
        "PIXEL_COORD_CANDIDATE_POOL_SIZE": 8,
        "PIXEL_COORD_BO_INITIAL_MASKS": 2,
        "PIXEL_COORD_BO_TRIALS": 1,
        "PIXEL_COORD_PROPOSAL_POOL_SIZE": 8,
        # TP共同学習モード
        "PIXEL_JOINT_TP": False,
        "PIXEL_JOINT_TP_EPOCHS": 1,
        "PIXEL_JOINT_TP_TRAIN_SIZE_PER_CLASS": 4,
        "PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS": 4,
        "PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS": 4,
        "PIXEL_JOINT_TP_BATCH_SIZE": 4,
        "PIXEL_JOINT_TP_EVAL_BATCH_SIZE": 4,
        "PIXEL_JOINT_TP_MODEL_SEED": 4242,
        "PIXEL_JOINT_TP_ACCURACY_THRESHOLD": 0.0,
        "PIXEL_JOINT_TP_TRIALS": 2,
        "PIXEL_JOINT_TP_MASK_SEEDS": (100, ),
        "PIXEL_JOINT_TP_FREQUENCY_MASKS": 2,
        "PIXEL_JOINT_TP_CANDIDATE_POOL_SIZE": 8,
        "PIXEL_JOINT_TP_BO_INITIAL_MASKS": 2,
        "PIXEL_JOINT_TP_BO_TRIALS": 1,
        "PIXEL_JOINT_TP_PROPOSAL_POOL_SIZE": 8,
    }
    with ExitStack() as stack:
        for name, value in values.items():
            stack.enter_context(mock.patch.object(config, name, value))
        stack.enter_context(
            mock.patch.object(optimize_pixels, "load_mnist", fake_load_mnist)
        )
        yield


def write_source_run(run_dir: Path):
    """``basic_cspsa.py`` が残すのと同じ形の学習結果を作る。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        torch.rand(SLM_SIZE, SLM_SIZE) * 6.28,
        run_dir / "W_phase_final.pth",
    )
    torch.save(
        {
            "model_type": "MLPClassifier",
            "state_dict": {},
            "input_dim": 4,
            "hidden_dims": (4, ),
            "dropout": 0.0,
            "num_classes": NUM_CLASSES,
            "class_pixels": [torch.tensor([0, 1]), torch.tensor([2, 3])],
            "initial_phase_seed": 321,
            "cluster_kmeans_seed": 654,
            "cluster_partition_id": "dummy",
            "mode": "sim",
            "slm_size": SLM_SIZE,
            "ccd_size": SLM_SIZE,
        },
        run_dir / "classifier_final.pth",
    )
    return run_dir


def build_joint_evaluator(optical):
    """テスト用に最小構成の :class:`JointTpEvaluator` を組み立てる。"""
    settings = JointTpSettings.from_config()
    (
        train_dataset,
        search_index_map,
        validation_images,
        validation_labels,
        test_images,
        test_labels,
    ) = optimize_pixels.build_joint_tp_data(settings)
    evaluator = JointTpEvaluator(
        optical,
        train_dataset,
        search_index_map,
        validation_images,
        validation_labels,
        test_images,
        test_labels,
        hidden_dims=(4, ),
        dropout=0.0,
        settings=settings,
    )
    return evaluator, search_index_map


class JointTpEvaluatorTest(unittest.TestCase):
    def test_initial_tp_and_clusters_are_shared_across_masks(self):
        """マスクが違っても初期TPとクラスタ分割が一致する。"""
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with patched_sim_config(root / "results", root / "tm"):
                (root / "tm").mkdir(parents=True)
                optical = OpticalSystem()
                try:
                    evaluator, _ = build_joint_evaluator(optical)

                    first_trainer = evaluator._train((0, 1, 2, 3), seed=7)
                    partition_id = evaluator.cluster_partition_id
                    second_trainer = evaluator._train((4, 5, 6, 7), seed=7)

                    # クラスタ分割は最初の候補で確定し、以降は同じものを使う。
                    self.assertEqual(
                        evaluator.cluster_partition_id, partition_id
                    )
                    self.assertEqual(
                        first_trainer.cluster_partition_id,
                        second_trainer.cluster_partition_id,
                    )
                    # 学習後のTPは異なる（TPを固定していない）。
                    self.assertFalse(
                        torch.allclose(first_trainer.W, second_trainer.W)
                    )
                finally:
                    optical.close()

    def test_same_mask_and_seed_reproduce_the_same_accuracy(self):
        """同じマスク・同じシードなら候補評価値が再現する。"""
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with patched_sim_config(root / "results", root / "tm"):
                (root / "tm").mkdir(parents=True)
                optical = OpticalSystem()
                try:
                    evaluator, _ = build_joint_evaluator(optical)
                    first = evaluator.evaluate((0, 2, 4, 6), seed=11)
                    second = evaluator.evaluate((0, 2, 4, 6), seed=11)
                    self.assertEqual(first, second)
                finally:
                    optical.close()

    def test_validation_split_does_not_overlap_training_pool(self):
        """候補学習の母集団と検証画像が重複しない。"""
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with patched_sim_config(root / "results", root / "tm"):
                (root / "tm").mkdir(parents=True)
                settings = JointTpSettings.from_config()
                (
                    train_dataset,
                    search_index_map,
                    validation_images,
                    validation_labels,
                    _,
                    _,
                ) = optimize_pixels.build_joint_tp_data(settings)

                from modules_basic.datasets import indices_by_class

                full_map = indices_by_class(train_dataset)
                for class_id in range(config.NUM_CLASSES):
                    pool = set(search_index_map[class_id])
                    held_out = set(full_map[class_id]) - pool
                    self.assertEqual(
                        len(held_out), settings.validation_size_per_class
                    )
                    self.assertFalse(pool & held_out)
                self.assertEqual(
                    len(validation_labels),
                    settings.validation_size_per_class * config.NUM_CLASSES,
                )
                self.assertEqual(len(validation_images), len(validation_labels))

    def test_initial_phase_seed_must_be_fixed(self):
        """INITIAL_PHASE_SEEDがNoneならTP共同学習モードを拒否する。"""
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with patched_sim_config(root / "results", root / "tm"):
                with mock.patch.object(config, "INITIAL_PHASE_SEED", None):
                    with self.assertRaises(ValueError):
                        JointTpSettings.from_config().validate()


class OptimizePixelsFlowTest(unittest.TestCase):
    def _run(self, joint_tp, **overrides):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            results_root = root / "results"
            with ExitStack() as stack:
                stack.enter_context(patched_sim_config(results_root, root / "tm"))
                for name, value in overrides.items():
                    stack.enter_context(mock.patch.object(config, name, value))
                (root / "tm").mkdir(parents=True)
                run_dir = write_source_run(results_root / "sim_source")
                optimization_dir = optimize_pixels.create_optimization_results_dir()
                args = SimpleNamespace(run_dir=run_dir, joint_tp=joint_tp)
                optimize_pixels.main(args, optimization_dir)

                report = (optimization_dir / "recommended_config.txt").read_text(
                    encoding="utf-8"
                )
            return report

    def _assert_report_is_usable(self, report, expected_method):
        """basic_cspsa.pyが読み取る値がそろっているか確かめる。"""
        self.assertIn(expected_method, report)
        self.assertIn("ピクセル数の採用基準: ", report)
        self.assertIn("MLP_INPUT_PIXELS = ", report)
        self.assertIn("MLP_PIXEL_INDICES = ", report)

        input_line = next(
            line for line in report.splitlines()
            if line.startswith("MLP_INPUT_PIXELS = ")
        )
        index_line = next(
            line for line in report.splitlines()
            if line.startswith("MLP_PIXEL_INDICES = ")
        )
        input_nodes = int(input_line.split("=")[1])
        indices = eval(index_line.split("=", maxsplit=1)[1].strip())  # noqa: S307
        self.assertEqual(len(indices), input_nodes)
        self.assertEqual(len(set(indices)), input_nodes)
        self.assertTrue(all(0 <= index < SLM_SIZE ** 2 for index in indices))
        return input_nodes

    def test_joint_tp_needs_no_previous_run(self):
        """TP非固定では過去の学習結果なしで完走する。

        候補ごとにTPを学習し直すので、保存済みTPもMLP重みも使わない。
        MLP構成はconfig.pyから取り、座標の候補プールへ先に入れる座標も持たない。
        """
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            results_root = root / "results"
            with patched_sim_config(results_root, root / "tm"):
                (root / "tm").mkdir(parents=True)
                results_root.mkdir(parents=True, exist_ok=True)
                optimization_dir = optimize_pixels.create_optimization_results_dir()
                # run_dir を渡さない（結果ディレクトリも存在しない）
                args = SimpleNamespace(run_dir=None, joint_tp=True)
                optimize_pixels.main(args, optimization_dir)
                report = (optimization_dir / "recommended_config.txt").read_text(
                    encoding="utf-8"
                )
        self._assert_report_is_usable(report, "TP非固定")
        self.assertIn("なし（透過行列とconfig.pyのみ）", report)

    def test_joint_tp_search_completes_and_writes_usable_recommendation(self):
        """TP非固定モードが最後まで通り、推奨座標を保存する。"""
        report = self._run(joint_tp=True)
        input_nodes = self._assert_report_is_usable(report, "TP非固定")
        # basic_cspsa.py はクラス数未満の入力数を扱えないため、
        # 探索側が下限を引き上げている。
        self.assertGreaterEqual(input_nodes, NUM_CLASSES)

    def test_fixed_tp_search_still_completes(self):
        """評価器の分離後もTP固定の既存経路が動く。"""
        report = self._run(joint_tp=False)
        self._assert_report_is_usable(report, "TP固定")
        self.assertIn("を満たす最小の入力数", report)

    def test_unreachable_threshold_is_reported(self):
        """目標精度に届かない場合、採用基準が変わったことを記録する。

        TPEは目標未達のとき「最小の入力数」ではなく「最高検証精度の入力数」を
        返す。この切り替えが記録されないと、入力数が最小化されたものと
        誤解したまま本実験に進んでしまう。
        """
        report = self._run(joint_tp=True, PIXEL_JOINT_TP_ACCURACY_THRESHOLD=1.0)
        self._assert_report_is_usable(report, "TP非固定")
        self.assertIn("最高検証精度の入力数を採用", report)
        self.assertNotIn("を満たす最小の入力数", report)


if __name__ == "__main__":
    unittest.main()
