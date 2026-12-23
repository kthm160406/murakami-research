"""初期TPの強度で入力ピクセルを選ぶ方式（compare_pixel_selection.py）のテスト。

GPU・MATLABなしで、小さなsim（SLM = CCD = 8px、2クラス）を使う。
精度そのものではなく、計画（旧 c-SPSA/plans/initial_tp_pixel_selection.md の4.6。コミット 92b663f にある）の
次の点を確かめる。

* 初期TPの作り方が Trainer と同じこと
* Fisher 比・組ごとの点数が手計算と合うこと
* 間隔の制約・入れ子の性質・足りないときに止まること
* 選択が学習の乱数を汚さないこと
* エポックごとに検証精度を測っても、最終の精度が変わらないこと
* 途中で止めて再開しても、止めなかった場合と同じ記録になること
"""
from __future__ import annotations

import csv
import itertools
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]  # c-SPSA/
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR / "tests"))  # sim_fixture
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "src"))

from lib import config  # noqa: E402
from lib.datasets import split_search_data  # noqa: E402
from lib.initial_tp_selection import (  # noqa: E402
    InitialTpSelector,
    effective_dimension,
    fisher_scores,
    initial_phase,
    pairwise_fisher_scores,
    select_dispersed,
    select_lda_greedy,
    select_mrmr,
    select_pairwise,
    selection_images,
    speckle_size,
)
from lib.mask_evaluators import JointTpEvaluator, JointTpSettings  # noqa: E402
from lib.optics import OpticalSystem  # noqa: E402
from lib.result_files import read_jsonl  # noqa: E402
from lib.trainer import Trainer  # noqa: E402
from lib.trials import make_trials  # noqa: E402

import compare_pixel_selection  # noqa: E402
import sim_fixture  # noqa: E402

#: 実行のたびに変わるため、記録の比較から外す項目。
VOLATILE = ("seconds", "finished_at")


def chebyshev(a, b, size):
    ra, ca = divmod(int(a), size)
    rb, cb = divmod(int(b), size)
    return max(abs(ra - rb), abs(ca - cb))


def script_args(**overrides):
    values = dict(pixels=[4], methods=["random", "fisher_dist"], trials=[1, 2],
                  min_dist=2, selection_images=6, track_validation=True,
                  optimized_mask=None, resume=None, threads=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def run_main(args, results_dir):
    """TMを同じにしてスクリプトを動かす。

    実測TMが無いとき、ランダムTMは OpticalSystem を作るときに PyTorch 全体の
    乱数から作られる。同じプロセスで何度も動かすと前の学習で乱数が進むため、
    毎回同じシードにそろえる。
    """
    torch.manual_seed(0)
    compare_pixel_selection.main(args, results_dir)


def stable(records):
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in records]


class InitialPhaseTest(unittest.TestCase):
    def test_matches_trainer(self):
        with TemporaryDirectory() as directory, sim_fixture.small_sim(Path(directory)):
            train, _ = sim_fixture.fake_load_mnist()
            index_map = {c: [i for i, label in enumerate(train.labels) if label == c]
                         for c in range(sim_fixture.NUM_CLASSES)}
            optical = OpticalSystem()
            try:
                trainer = Trainer(optical, train, index_map, initial_phase_seed=777,
                                  save_figures=False, verbose=False)
            finally:
                optical.close()
            self.assertTrue(torch.equal(trainer.W, initial_phase(777)))
            self.assertFalse(torch.equal(initial_phase(777), initial_phase(778)))

    def test_does_not_touch_global_rng(self):
        with TemporaryDirectory() as directory, sim_fixture.small_sim(Path(directory)):
            before = torch.get_rng_state()
            initial_phase(5)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))


class FisherScoreTest(unittest.TestCase):
    def test_values_match_hand_calculation(self):
        # 3クラス × 2枚 × 2画素。
        features = torch.tensor([[1.0, 0.0], [3.0, 0.0],
                                 [5.0, 1.0], [5.0, 3.0],
                                 [0.0, 2.0], [2.0, 2.0]])
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        with mock.patch.object(config, "NUM_CLASSES", 3):
            scores = fisher_scores(features, labels)
            pairs = pairwise_fisher_scores(features, labels)
        # 画素0: 平均 (2, 5, 1)、母分散 (1, 0, 1)。
        between0 = (2 - 5) ** 2 + (2 - 1) ** 2 + (5 - 1) ** 2
        # 画素1: 平均 (0, 2, 2)、母分散 (0, 1, 0)。
        between1 = (0 - 2) ** 2 + (0 - 2) ** 2 + (2 - 2) ** 2
        eps = 1e-8
        np.testing.assert_allclose(scores.numpy(),
                                   [between0 / (2 + eps), between1 / (1 + eps)])
        np.testing.assert_allclose(pairs.numpy(), [
            [9 / (1 + 0 + eps), 4 / (0 + 1 + eps)],   # (0, 1)
            [1 / (1 + 1 + eps), 4 / (0 + 0 + eps)],   # (0, 2)
            [16 / (0 + 1 + eps), 0 / (1 + 0 + eps)],  # (1, 2)
        ])

    def test_speckle_size_is_positive(self):
        with mock.patch.object(config, "CCD_SIZE", 16):
            generator = torch.Generator().manual_seed(0)
            field = torch.rand(4, 16, 16, generator=generator)
            # 2px の塊にして相関長を持たせる。
            blocky = field[:, ::2, ::2].repeat_interleave(2, 1).repeat_interleave(2, 2)
            width = speckle_size(blocky.reshape(4, -1))
        self.assertTrue(1.0 < width < 6.0, width)


class SelectionRuleTest(unittest.TestCase):
    def setUp(self):
        self.patch = mock.patch.object(config, "CCD_SIZE", 8)
        self.patch.start()
        generator = torch.Generator().manual_seed(3)
        self.scores = torch.rand(64, generator=generator, dtype=torch.float64)
        self.pair_scores = torch.rand(6, 64, generator=generator, dtype=torch.float64)

    def tearDown(self):
        self.patch.stop()

    def test_spacing(self):
        chosen = select_dispersed(self.scores, 6, 3)
        for a, b in itertools.combinations(chosen.tolist(), 2):
            self.assertGreaterEqual(chebyshev(a, b, 8), 3)
        paired = select_pairwise(self.pair_scores, 6, 3)
        for a, b in itertools.combinations(paired.tolist(), 2):
            self.assertGreaterEqual(chebyshev(a, b, 8), 3)

    def test_zero_distance_is_plain_top_n(self):
        top = torch.argsort(self.scores, descending=True)[:10]
        self.assertEqual(select_dispersed(self.scores, 10, 0).tolist(), top.tolist())
        self.assertEqual(select_dispersed(self.scores, 10, 1).tolist(), top.tolist())

    def test_pairwise_takes_each_pair_in_turn(self):
        first = select_pairwise(self.pair_scores, 6, 0)
        expected = [int(torch.argmax(row)) for row in self.pair_scores]
        # 同じ画素が2つの組で1位なら、後の組は次点を取るので、重複なしで比べる。
        self.assertEqual(len(set(first.tolist())), 6)
        self.assertEqual(first[0].item(), expected[0])

    def test_nested(self):
        for distance in (0, 2, 3):
            small = select_dispersed(self.scores, 3, distance)
            large = select_dispersed(self.scores, 5, distance)
            self.assertEqual(small.tolist(), large[:3].tolist())
            small = select_pairwise(self.pair_scores, 4, distance)
            large = select_pairwise(self.pair_scores, 7, distance)
            self.assertEqual(small.tolist(), large[:4].tolist())

    def test_shortage_raises(self):
        # 8px の CCD で間隔 8px なら1点しか置けない。
        self.assertEqual(len(select_dispersed(self.scores, 1, 8)), 1)
        with self.assertRaises(ValueError):
            select_dispersed(self.scores, 2, 8)
        with self.assertRaises(ValueError):
            select_pairwise(self.pair_scores, 2, 8)


class RedundancyAwareSelectionTest(unittest.TestCase):
    """mrmr と lda_greedy は、選んだ画素と同じ動きをする画素を重ねて選ばない。"""

    def setUp(self):
        generator = torch.Generator().manual_seed(7)
        labels = torch.arange(2).repeat_interleave(200)
        signal = labels.double() * 2 - 1
        noise = torch.randn(400, 10, generator=generator, dtype=torch.float64)
        features = noise.clone()
        # 画素0と1はほぼ同じで、どちらも一番見分けやすい。
        features[:, 0] = 2.0 * signal + 0.3 * noise[:, 0]
        features[:, 1] = features[:, 0] + 0.01 * noise[:, 1]
        # 画素2は少し弱いが、画素0・1とは独立に見分けられる。
        features[:, 2] = 1.2 * signal + 1.0 * noise[:, 2]
        self.features, self.labels = features, labels
        self.patch = mock.patch.object(config, "NUM_CLASSES", 2)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_skips_duplicated_pixel(self):
        top = select_dispersed(fisher_scores(self.features, self.labels), 3, 0).tolist()
        self.assertEqual(sorted(top[:2]), [0, 1])  # 上から取ると重複した2つを取る
        chosen = select_lda_greedy(self.features, self.labels, 2).tolist()
        self.assertIn(chosen[0], (0, 1))
        self.assertEqual(chosen[1], 2)

    def test_mrmr_is_less_redundant_than_top(self):
        # mRMR（FCQ型）は冗長さを相関係数で測るので、クラス信号による相関まで
        # 冗長と数え、関連の差が大きいと重複を避けきれないことがある。
        # ここでは上から取るより冗長さが下がることだけを確かめる。
        top = select_dispersed(fisher_scores(self.features, self.labels), 4, 0).tolist()
        chosen = select_mrmr(self.features, self.labels, 4).tolist()
        self.assertGreaterEqual(effective_dimension(self.features, chosen),
                                effective_dimension(self.features, top))

    def test_nested(self):
        for select in (select_mrmr, select_lda_greedy):
            small = select(self.features, self.labels, 3).tolist()
            large = select(self.features, self.labels, 6).tolist()
            self.assertEqual(large[:3], small)
            self.assertEqual(len(set(large)), 6)

    def test_effective_dimension(self):
        self.assertAlmostEqual(effective_dimension(self.features, [0, 1]), 1.0, places=3)
        self.assertGreater(effective_dimension(self.features, [3, 4, 5, 6]), 3.5)


class SmallSimTest(unittest.TestCase):
    """小さなsimで、実際に撮影・学習する。"""

    def _evaluator(self, optical, **settings):
        joint = JointTpSettings.from_config()
        if settings:
            joint = JointTpSettings(**{**joint.__dict__, **settings})
        train, test = sim_fixture.fake_load_mnist()
        index_map, v_images, v_labels, t_images, t_labels = split_search_data(
            train, test, joint)
        evaluator = JointTpEvaluator(optical, train, index_map, v_images, v_labels,
                                     t_images, t_labels, (4,), 0.0, joint)
        return evaluator, train, index_map

    def test_selection_does_not_consume_rng(self):
        with TemporaryDirectory() as directory, sim_fixture.small_sim(Path(directory)):
            optical = OpticalSystem()
            try:
                evaluator, train, index_map = self._evaluator(optical)
                images, labels = selection_images(train, index_map, 6)
                trial = make_trials([1])[0]
                selector = InitialTpSelector(optical, images, labels, trial, min_dist=2,
                                             mismatch_seed_offset=10000, batch_size=4)
                states = (torch.get_rng_state(), np.random.get_state()[1].copy())
                for method in ("fisher_top", "fisher_dist", "fisher_pair", "fisher_mismatch",
                               "mrmr", "lda_greedy"):
                    selector.select(method, 4)
                self.assertTrue(torch.equal(states[0], torch.get_rng_state()))
                self.assertTrue(np.array_equal(states[1], np.random.get_state()[1]))
                self.assertNotEqual(selector.phase_seed_for("fisher_mismatch"),
                                    selector.phase_seed_for("fisher_dist"))
            finally:
                optical.close()

    def test_tracking_validation_keeps_final_accuracy(self):
        with TemporaryDirectory() as directory, sim_fixture.small_sim(Path(directory)):
            optical = OpticalSystem()
            try:
                evaluator, _, _ = self._evaluator(optical, epochs=3)
                trial = make_trials([1])[0]
                columns = [0, 9, 18, 27]
                plain = evaluator.evaluate_trial(columns, trial, with_test=True)
                tracked = evaluator.evaluate_trial(columns, trial, with_test=True,
                                                   track_validation=True)
            finally:
                optical.close()
        self.assertEqual(plain.validation_accuracy, tracked.validation_accuracy)
        self.assertEqual(plain.test_accuracy, tracked.test_accuracy)
        self.assertEqual(plain.test_class_accuracies, tracked.test_class_accuracies)
        self.assertIsNone(plain.validation_curve)
        self.assertEqual(len(tracked.validation_curve), 3)
        self.assertEqual(len(tracked.train_curve), 3)
        self.assertEqual(tracked.validation_curve[-1], tracked.validation_accuracy)


class ScriptTest(unittest.TestCase):
    def test_selection_does_not_change_random_runs(self):
        """他の方式を同じ試行で挟んでも、random の結果は完全に同じ。"""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with sim_fixture.small_sim(root, compare_pixel_selection):
                alone, mixed = root / "alone", root / "mixed"
                alone.mkdir()
                mixed.mkdir()
                run_main(script_args(methods=["random"]), alone)
                run_main(script_args(methods=["fisher_dist", "fisher_pair", "random"]), mixed)
            keys = ("validation_accuracy", "test_accuracy", "validation_curve",
                    "train_curve", "test_class_accuracies", "columns")
            first = [{k: r[k] for k in keys} for r in read_jsonl(alone / "runs.jsonl")]
            second = [{k: r[k] for k in keys} for r in read_jsonl(mixed / "runs.jsonl")
                      if r["method"] == "random"]
        self.assertEqual(first, second)

    def test_resume_gives_same_records(self):
        methods = ["random", "fisher_top", "fisher_dist", "fisher_pair", "fisher_mismatch",
                   "mrmr", "lda_greedy"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with sim_fixture.small_sim(root, compare_pixel_selection):
                straight, resumed = root / "straight", root / "resumed"
                straight.mkdir()
                resumed.mkdir()
                run_main(script_args(methods=methods, pixels=[4, 6]), straight)

                original = JointTpEvaluator.evaluate_trial
                calls = {"n": 0}

                def flaky(self, *args, **kwargs):
                    if calls["n"] == 7:
                        raise KeyboardInterrupt
                    calls["n"] += 1
                    return original(self, *args, **kwargs)

                with mock.patch.object(JointTpEvaluator, "evaluate_trial", flaky):
                    with self.assertRaises(KeyboardInterrupt):
                        run_main(script_args(methods=methods, pixels=[4, 6]), resumed)
                self.assertEqual(len(read_jsonl(resumed / "runs.jsonl")), 7)
                resume_args = script_args(
                    pixels=None, methods=None, trials=None, min_dist=None,
                    selection_images=None, track_validation=False, resume=resumed)
                run_main(resume_args, resumed)

                # 学習条件を変えて再開しようとすると止まる。
                with mock.patch.object(config, "PIXEL_JOINT_TP_TRAIN_SIZE_PER_CLASS", 6):
                    with self.assertRaises(RuntimeError):
                        run_main(resume_args, resumed)

            first = stable(read_jsonl(straight / "runs.jsonl"))
            second = stable(read_jsonl(resumed / "runs.jsonl"))
            self.assertEqual(len(first), 2 * 2 * len(methods))
            self.assertEqual(first, second)

            # 出力がひととおりそろう。
            run_dir = straight / "selection" / "trial1_fisher_mismatch_N4"
            for name in ("columns.json", "scores_initial.npy", "scores_selection.npy",
                         "scores_final.npy"):
                self.assertTrue((run_dir / name).exists(), name)
            self.assertFalse(
                (straight / "selection" / "trial1_fisher_dist_N4" / "scores_selection.npy").exists())
            self.assertEqual(np.load(run_dir / "scores_final.npy").shape, (64,))
            for name in ("selection_summary.csv", "selection_trials.csv",
                         "selection_difference.csv", "selection_curves.csv",
                         "selection_class.csv", "selection_scores.csv",
                         "selection_count_curve.csv", "README.txt"):
                self.assertTrue((straight / "excel" / name).exists(), name)
            self.assertTrue((straight / "summary.txt").exists())
            with (straight / "excel" / "selection_difference.csv").open(
                    encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            comparisons = {row["比較"] for row in rows}
            self.assertIn("fisher_dist−random", comparisons)
            self.assertIn("fisher_dist−fisher_mismatch", comparisons)

            # 同じ試行なら、どの方式もクラスタ分割と学習の出発点が同じ。
            records = read_jsonl(straight / "runs.jsonl")
            for trial in (1, 2):
                ids = {r["cluster_partition_id"] for r in records if r["trial_index"] == trial}
                self.assertEqual(len(ids), 1)
            # 入れ子：少ない画素数の選択は、多い画素数の選択の先頭と一致する。
            by = {(r["method"], r["input_pixels"], r["trial_index"]): r for r in records}
            for method in methods:
                small = by[(method, 4, 1)]["columns"]
                large = by[(method, 6, 1)]["columns"]
                if method == "random":
                    # random は昇順に並べた座標なので、集合として含まれることを見る。
                    self.assertLessEqual(set(small), set(large))
                else:
                    self.assertEqual(large[:4], small)

    def test_rejects_unknown_method_and_missing_optimized_mask(self):
        with self.assertRaises(SystemExit):
            compare_pixel_selection.parse_args(["--methods", "random,unknown"])
        with self.assertRaises(SystemExit):
            compare_pixel_selection.parse_args(["--resume", "x", "--pixels", "52"])
        with self.assertRaises(ValueError):
            compare_pixel_selection.options_from_args(script_args(methods=["optimized"]))
        self.assertEqual(compare_pixel_selection.parse_trials("41-43,50"), [41, 42, 43, 50])

    def test_summary_helpers(self):
        self.assertEqual(compare_pixel_selection.epochs_to_target([0.9, 0.96, 0.97]), 2)
        self.assertEqual(compare_pixel_selection.epochs_to_target([0.9, 0.94]), 3)
        self.assertAlmostEqual(compare_pixel_selection.sign_test_p(10, 0), 2 / 1024)
        self.assertEqual(compare_pixel_selection.sign_test_p(3, 3), 1.0)
        d = compare_pixel_selection.paired_difference([1.0, 2.0, 3.0])
        self.assertAlmostEqual(d["low"], 2 - 4.302652729911275 * (1 / 3 ** 0.5), places=6)


if __name__ == "__main__":
    unittest.main()
