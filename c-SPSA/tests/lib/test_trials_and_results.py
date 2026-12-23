"""試行の定義、結果ファイルの読み書き、初期TPの生成のテスト。"""
from __future__ import annotations

import math
import statistics
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]  # c-SPSA/
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR / "tests"))  # sim_fixture

from lib import config  # noqa: E402
from lib.clustering import build_clusters, cluster_partition_id  # noqa: E402
from lib.datasets import indices_by_class  # noqa: E402
from lib.optics import OpticalSystem, measured_tm_id  # noqa: E402
from lib.spsa import cluster_perturbation  # noqa: E402
from lib.result_files import (  # noqa: E402
    append_jsonl,
    describe,
    pct,
    prepare_settings,
    read_jsonl,
    write_excel_csv,
    write_excel_readme,
)
from lib.trainer import Trainer  # noqa: E402
from lib.trials import check_trial_groups, make_trials  # noqa: E402

import sim_fixture  # noqa: E402


class TrialTest(unittest.TestCase):
    def test_seeds_follow_previous_rules(self):
        """試行1の初期TPは従来の値、学習シード・座標シードは9000+i、1000+i。"""
        trial = make_trials([1])[0]
        self.assertEqual(trial.phase_seed, config.INITIAL_PHASE_SEED)
        self.assertEqual((trial.training_seed, trial.pixel_seed), (9001, 1001))
        self.assertEqual(make_trials([41])[0].phase_seed, config.INITIAL_PHASE_SEED + 40)

    def test_invalid_trials_are_rejected(self):
        for indices in ([], [0], [1, 1]):
            with self.assertRaises(ValueError):
                make_trials(indices)

    def test_final_trials_must_not_overlap_search(self):
        check_trial_groups()
        with mock.patch.object(config, "COMPARISON_TRIALS", (3, 50)), \
                mock.patch.object(config, "COMPARISON_ALLOW_SEARCH_OVERLAP", False):
            with self.assertRaises(ValueError):
                check_trial_groups()
        with mock.patch.object(config, "COORD_FINAL_TRIALS", (3, 35)):
            with self.assertRaises(ValueError):
                check_trial_groups()

    def test_comparison_may_overlap_search_when_allowed(self):
        """許可すれば比較と探索の重なりは警告だけ。最終確認との重なりは止める。"""
        with mock.patch.object(config, "COMPARISON_TRIALS", (3, 50)), \
                mock.patch.object(config, "COMPARISON_ALLOW_SEARCH_OVERLAP", True), \
                mock.patch("builtins.print") as printed:
            check_trial_groups()
        self.assertIn("[WARN]", printed.call_args[0][0])
        with mock.patch.object(config, "COMPARISON_TRIALS", (35, 50)), \
                mock.patch.object(config, "COMPARISON_ALLOW_SEARCH_OVERLAP", True):
            with self.assertRaises(ValueError):
                check_trial_groups()


class ResultFilesTest(unittest.TestCase):
    def test_describe_uses_sample_sd_and_standard_error(self):
        values = [0.90, 0.92, 0.95]
        stats = describe(values)
        self.assertAlmostEqual(stats.sd, statistics.stdev(values))
        self.assertAlmostEqual(stats.se, statistics.stdev(values) / math.sqrt(3))
        single = describe([0.9])
        self.assertIsNone(single.sd)
        self.assertIsNone(single.se)

    def test_excel_csv_opens_in_excel(self):
        """BOM付きUTF-8・CRLF、Noneは空のセル、精度は%で小数点以下3桁。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "excel" / "a.csv"
            write_excel_csv(path, ["ピクセル数", "平均[%]", "合格(1/0)"],
                            [[4, pct(0.912356), True], [12, None, False]])
            raw = path.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        text = raw.decode("utf-8-sig")
        self.assertEqual(text, "ピクセル数,平均[%],合格(1/0)\r\n4,91.236,1\r\n12,,0\r\n")

    def test_truncated_last_line_is_removed_before_appending(self):
        """途中で切れた最終行を取り除くので、その後の追記と読み込みが壊れない。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            append_jsonl(path, {"a": 1})
            with path.open("a", encoding="utf-8") as handle:
                handle.write('{"a": ')
            self.assertEqual(read_jsonl(path), [{"a": 1}])
            append_jsonl(path, {"a": 2})
            self.assertEqual(read_jsonl(path), [{"a": 1}, {"a": 2}])

    def test_excel_readme_uses_single_crlf(self):
        with TemporaryDirectory() as directory:
            write_excel_readme(Path(directory), [("a.csv", "中身", "グラフ")])
            raw = (Path(directory) / "README.txt").read_bytes()
        self.assertIn(b"\r\n", raw)
        self.assertNotIn(b"\r\r\n", raw)

    def test_missing_measured_tm_stops_unless_allowed(self):
        """実測TMが無ければ止める。ランダムTMを許可したときだけ "random" になる。"""
        with TemporaryDirectory() as directory:
            with mock.patch.object(config, "TM_DIR", Path(directory)), \
                    mock.patch.object(config, "ALLOW_RANDOM_TM", False):
                with self.assertRaises(FileNotFoundError):
                    measured_tm_id()
            with mock.patch.object(config, "TM_DIR", Path(directory)), \
                    mock.patch.object(config, "ALLOW_RANDOM_TM", True):
                self.assertEqual(measured_tm_id(), "random")

    def test_resume_rejects_changed_settings(self):
        with TemporaryDirectory() as directory:
            prepare_settings(directory, {"epochs": 20, "trials": (1, 2)}, resume=False)
            prepare_settings(directory, {"epochs": 20, "trials": [1, 2]}, resume=True)
            with self.assertRaises(RuntimeError):
                prepare_settings(directory, {"epochs": 5, "trials": [1, 2]}, resume=True)


class InitialPhaseTest(unittest.TestCase):
    def test_trainer_uses_given_seed_on_cpu_generator(self):
        """初期TPはCPUの生成器から作る。省略時はINITIAL_PHASE_SEED。"""
        with TemporaryDirectory() as directory:
            with sim_fixture.small_sim(Path(directory)):
                train, _ = sim_fixture.fake_load_mnist()
                index_map = indices_by_class(train)
                optical = OpticalSystem()
                kwargs = dict(class_pixels=[torch.tensor([0, 1]), torch.tensor([2, 3])],
                              save_figures=False, verbose=False)
                given = Trainer(optical, train, index_map, initial_phase_seed=77, **kwargs)
                default = Trainer(optical, train, index_map, **kwargs)
        for trainer, seed in ((given, 77), (default, 321)):
            expected = torch.rand(8, 8, generator=torch.Generator().manual_seed(seed)) * 2 * math.pi
            self.assertTrue(torch.equal(trainer.W, expected))
            self.assertEqual(trainer.initial_phase_seed, seed)

    def test_spsa_signs_come_from_the_cpu_generator(self):
        """SPSAの摂動符号はCPUの乱数で引く（GPU機でもCPU機と同じ道筋になる）。"""
        torch.manual_seed(5)
        delta = cluster_perturbation((4, 4), [0, 3, 7, 9], torch.device("cpu"))
        torch.manual_seed(5)
        expected = (torch.randint(0, 2, (4,)) * 2 - 1).float()
        self.assertTrue(torch.equal(delta.flatten()[[0, 3, 7, 9]], expected))
        self.assertEqual(int(delta.abs().sum()), 4)

    def test_cluster_partition_of_trial_1_is_unchanged(self):
        """128pxでも、試行1のクラスタ分割は前タームと同じ（ID 230404e888713010）。"""
        generator = torch.Generator().manual_seed(config.INITIAL_PHASE_SEED)
        phase = torch.rand(128, 128, generator=generator) * 2 * math.pi
        with mock.patch.object(config, "NUM_CLUSTERS", 3), \
                mock.patch.object(config, "CLUSTER_KMEANS_SEED", 42):
            clusters = build_clusters(phase)
        self.assertEqual(cluster_partition_id(clusters, 128 * 128), "230404e888713010")


if __name__ == "__main__":
    unittest.main()
