"""学習の途中経過の保存と再開（Trainer.run の checkpoint_path）のテスト。

実機では1回の学習に数時間かかるので、途中で止まってもエポックの区切りから
続けられるようにしてある。ここでは小さなsim設定で次を確かめる。

* 途中で止めて再開した学習が、止めずに学習した場合と完全に一致すること
  （位相・分類器・学習曲線。乱数の状態まで戻っていないと一致しない）
* 条件の違う途中経過は読み込まずに止まること
* 比較スクリプトで1回の学習の途中に止めても、再開すると止めなかった場合と
  同じ結果になり、再開したことが記録に残ること
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]  # c-SPSA/
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR / "tests"))  # sim_fixture
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config  # noqa: E402
from lib.datasets import indices_by_class  # noqa: E402
from lib.optics import OpticalSystem  # noqa: E402
from lib.pixel_optimization import seed_everything  # noqa: E402
from lib.pixel_selection import split_into_class_groups  # noqa: E402
from lib.trainer import Trainer  # noqa: E402

import compare_pixel_coordinates  # noqa: E402
from sim_fixture import fake_load_mnist, small_sim  # noqa: E402
from test_coordinate_comparison import (  # noqa: E402
    patched_sim_config,
    write_optimization_log,
)

EPOCHS = 3


def stop_at_epoch(stop_epoch):
    """``stop_epoch`` 番目のエポックを始めたところで1回だけ止める ``_run_epoch``。"""
    original = Trainer._run_epoch
    stopped = []

    def run_epoch(self, epoch):
        if epoch == stop_epoch and not stopped:
            stopped.append(epoch)
            raise KeyboardInterrupt
        return original(self, epoch)

    return run_epoch


class TrainerCheckpointTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Dropoutを入れて、分類器の学習が使う乱数まで戻っているかも確かめる。
        context = small_sim(self.root, CLASSIFIER_DROPOUT=0.2)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.optical = OpticalSystem()
        self.train_dataset, _ = fake_load_mnist()
        self.index_map = indices_by_class(self.train_dataset)

    def make_trainer(self, phase_seed=11):
        seed_everything(7)
        return Trainer(
            self.optical, self.train_dataset, self.index_map,
            class_pixels=split_into_class_groups([1, 5, 9, 20]),
            initial_phase_seed=phase_seed, save_figures=False, verbose=False,
        )

    def assert_same_training(self, expected, actual):
        self.assertTrue(torch.equal(expected.W, actual.W))
        self.assertTrue(torch.equal(expected.velocity, actual.velocity))
        self.assertEqual(expected.loss_log, actual.loss_log)
        self.assertEqual(expected.accuracy_log, actual.accuracy_log)
        self.assertEqual(expected.step, actual.step)
        self.assertEqual(expected.best_accuracy, actual.best_accuracy)
        for name, value in expected.classifier.state_dict().items():
            self.assertTrue(torch.equal(value, actual.classifier.state_dict()[name]), name)

    def test_resumed_training_matches_uninterrupted_training(self):
        """エポック2の後で止めて再開すると、止めずに学習した場合と同じになる。"""
        reference = self.make_trainer()
        reference.run(EPOCHS)

        checkpoint = self.root / "checkpoint.pt"
        with mock.patch.object(Trainer, "_run_epoch", stop_at_epoch(3)):
            with self.assertRaises(KeyboardInterrupt):
                self.make_trainer().run(EPOCHS, checkpoint_path=checkpoint)
        self.assertTrue(checkpoint.exists())

        seed_everything(999)  # 再開までに乱数が進んでいても、途中経過から戻ること
        resumed = self.make_trainer()
        resumed.run(EPOCHS, checkpoint_path=checkpoint)

        self.assertEqual(resumed.resumed_from_epoch, 2)
        self.assertIsNone(reference.resumed_from_epoch)
        self.assert_same_training(reference, resumed)

    def test_finished_training_is_not_repeated(self):
        """全エポック済みの途中経過からは、学習せずにそのまま評価へ進める。"""
        checkpoint = self.root / "checkpoint.pt"
        finished = self.make_trainer()
        finished.run(EPOCHS, checkpoint_path=checkpoint)

        with mock.patch.object(Trainer, "_run_epoch") as run_epoch:
            again = self.make_trainer()
            again.run(EPOCHS, checkpoint_path=checkpoint)
        run_epoch.assert_not_called()
        self.assertEqual(again.resumed_from_epoch, EPOCHS)
        self.assert_same_training(finished, again)

    def test_checkpoint_of_another_training_is_rejected(self):
        """初期TPやエポック数の違う途中経過は読み込まない。"""
        checkpoint = self.root / "checkpoint.pt"
        with mock.patch.object(Trainer, "_run_epoch", stop_at_epoch(2)):
            with self.assertRaises(KeyboardInterrupt):
                self.make_trainer(phase_seed=11).run(EPOCHS, checkpoint_path=checkpoint)

        with self.assertRaisesRegex(RuntimeError, "initial_phase_seed"):
            self.make_trainer(phase_seed=12).run(EPOCHS, checkpoint_path=checkpoint)
        with self.assertRaisesRegex(RuntimeError, "epochs"):
            self.make_trainer(phase_seed=11).run(EPOCHS + 1, checkpoint_path=checkpoint)


class ComparisonCheckpointTest(unittest.TestCase):
    def _compare(self, root, interrupt_at_epoch=None):
        """2試行×2条件の比較を走らせ、runs.jsonl の記録と最初の学習の最終位相を返す。

        ``interrupt_at_epoch`` を渡すと、最初の学習のそのエポックで1回止めてから
        ``--resume`` で再開する。
        """
        with patched_sim_config(root / "results", root / "tm"), \
                mock.patch.object(config, "EPOCHS", 2):
            (root / "tm").mkdir(parents=True)
            optimization_dir = write_optimization_log(root / "results" / "opt")
            comparison_dir = compare_pixel_coordinates.create_comparison_dir()
            args = SimpleNamespace(pixel_optimization_results=optimization_dir,
                                   mode=None, repeats=2, resume=None)
            # ランダムTMは起動のたびに作り直されるので、止める前と再開後で同じTMにする。
            torch.manual_seed(0)
            if interrupt_at_epoch is not None:
                with mock.patch.object(Trainer, "_run_epoch",
                                       stop_at_epoch(interrupt_at_epoch)):
                    with self.assertRaises(KeyboardInterrupt):
                        compare_pixel_coordinates.main(args, comparison_dir)
                self.assertTrue(
                    (comparison_dir / "optimized_01"
                     / compare_pixel_coordinates.CHECKPOINT_NAME).exists())
                args.resume = comparison_dir
                torch.manual_seed(0)
            compare_pixel_coordinates.main(args, comparison_dir)
            records = compare_pixel_coordinates.read_jsonl(comparison_dir / "runs.jsonl")
            phase = torch.load(comparison_dir / "optimized_01" / "W_phase_final.pth")
            return records, phase

    def test_run_interrupted_mid_training_resumes_from_checkpoint(self):
        """1回の学習の途中で止めても、再開後の結果は止めなかった場合と同じ。"""
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            reference, reference_phase = self._compare(Path(first))
            resumed, resumed_phase = self._compare(Path(second), interrupt_at_epoch=2)

        self.assertTrue(torch.equal(reference_phase, resumed_phase))
        self.assertEqual(len(resumed), 4)
        self.assertEqual(resumed[0]["resumed_from_epoch"], 1)
        self.assertEqual([r["resumed_from_epoch"] for r in resumed[1:]], [None] * 3)
        self.assertEqual([r["test_accuracy"] for r in reference],
                         [r["test_accuracy"] for r in resumed])
        self.assertEqual([r["best_train_accuracy"] for r in reference],
                         [r["best_train_accuracy"] for r in resumed])


if __name__ == "__main__":
    unittest.main()
