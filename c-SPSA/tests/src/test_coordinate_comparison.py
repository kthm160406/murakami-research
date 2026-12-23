"""座標比較スクリプト（compare_pixel_coordinates.py）の内部テスト。

小さなsim設定で2回×2条件を実際に走らせ、比較の前提が守られているかを見る。
精度そのものではなく、次の4点を検証する。

* 初期TPは試行ごとに変わり、同じ試行の2条件では初期TPとクラスタ分割が一致すること
* 最適化座標は毎回同じ、ランダム座標は試行ごとに変わること
* 試行ごとの結果ディレクトリ、summary、Excel用CSVが作られること
* 回数が試行の数を超えたら実行を拒否すること
"""
from __future__ import annotations

import csv
import math
import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]  # c-SPSA/
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "src"))

from lib import config, experiment  # noqa: E402

import compare_pixel_coordinates  # noqa: E402

SLM_SIZE = 8
NUM_CLASSES = 2
INPUT_PIXELS = 4
RECOMMENDED = (3, 11, 25, 40)


class FakeMnist:
    """MNISTの代わりに使う小さな合成データセット。"""

    def __init__(self, n_per_class, seed):
        generator = torch.Generator().manual_seed(seed)
        self.labels = [c for c in range(NUM_CLASSES) for _ in range(n_per_class)]
        images = torch.rand(len(self.labels), 1, SLM_SIZE, SLM_SIZE,
                            generator=generator)
        offsets = torch.tensor(self.labels, dtype=torch.float32)
        self.images = (images + 0.3 * offsets[:, None, None, None]) * math.pi

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def fake_load_mnist():
    return FakeMnist(8, seed=1), FakeMnist(4, seed=2)


@contextmanager
def patched_sim_config(results_root: Path, tm_dir: Path):
    """CPUで数秒に収まる小さなsim設定へ一時的に差し替える。"""
    values = {
        "MODE": "sim",
        "DEVICE": torch.device("cpu"),
        "RESULTS_ROOT": results_root,
        "TM_DIR": tm_dir,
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
        "MLP_INPUT_PIXELS": INPUT_PIXELS,
        "MLP_PIXEL_INDICES": None,
        "PIXEL_SELECTION_SEED": None,
        "CLASSIFIER_HIDDEN_DIMS": (4, ),
        "CLASSIFIER_DROPOUT": 0.0,
    }
    with ExitStack() as stack:
        for name, value in values.items():
            stack.enter_context(mock.patch.object(config, name, value))
        stack.enter_context(
            mock.patch.object(compare_pixel_coordinates, "load_mnist", fake_load_mnist)
        )
        # 図の書き出し（plotly + kaleido）は1枚あたり数秒かかり、
        # 16回分では検証内容と無関係にテストが数分になる。
        # チェックポイント保存は検証対象なので残す。
        stack.enter_context(mock.patch.object(experiment, "visualize"))
        stack.enter_context(mock.patch.object(experiment, "inspection"))
        stack.enter_context(
            mock.patch("lib.trainer.visualize.save_pixel_selection")
        )
        yield


def write_optimization_log(directory: Path):
    """TP非固定の最適化ログと同じ形のファイルを作る。"""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "execution_log.txt").write_text(
        "[SETUP] 入力ファイル: 透過行列とMNISTのみ（学習結果は使用しません）\n"
        f"推奨ピクセル数: {INPUT_PIXELS}\n"
        f"config貼り付け用: MLP_PIXEL_INDICES = {RECOMMENDED}\n",
        encoding="utf-8",
    )
    return directory


class CoordinateComparisonTest(unittest.TestCase):
    def _run(self, repeats=2):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            results_root = root / "results"
            with patched_sim_config(results_root, root / "tm"):
                (root / "tm").mkdir(parents=True)
                optimization_dir = write_optimization_log(results_root / "opt")
                comparison_dir = compare_pixel_coordinates.create_comparison_dir()
                args = SimpleNamespace(
                    pixel_optimization_results=optimization_dir,
                    mode=None,
                    repeats=repeats,
                    resume=None,
                )
                compare_pixel_coordinates.main(args, comparison_dir)

                with (comparison_dir / "summary.csv").open(encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                summary = (comparison_dir / "summary.txt").read_text(encoding="utf-8")
                excel = {}
                for path in (comparison_dir / "excel").glob("*.csv"):
                    with path.open(encoding="utf-8-sig") as handle:
                        excel[path.name] = list(csv.DictReader(handle))
                pixels = {}
                for row in rows:
                    checkpoint = torch.load(
                        comparison_dir / row["run_name"] / "classifier_final.pth",
                        map_location="cpu", weights_only=False)
                    pixels[row["run_name"]] = tuple(
                        torch.cat(checkpoint["class_pixels"]).tolist())
            return rows, summary, pixels, excel

    def test_initial_tp_changes_per_trial_and_matches_within_trial(self):
        """初期TPは試行ごとに変わり、同じ試行の2条件では初期TPとクラスタ分割が同じ。"""
        rows, _, _, _ = self._run()
        self.assertEqual(len(rows), 4)
        by_trial = {}
        for row in rows:
            by_trial.setdefault(row["trial_index"], []).append(row)
        self.assertEqual(sorted(by_trial, key=int),
                         [str(i) for i in config.COMPARISON_TRIALS[:2]])
        for pair in by_trial.values():
            self.assertEqual(len({row["initial_phase_seed"] for row in pair}), 1)
            self.assertEqual(len({row["cluster_partition_id"] for row in pair}), 1)
        self.assertEqual(len({row["initial_phase_seed"] for row in rows}), 2)
        self.assertEqual({row["input_pixels"] for row in rows}, {str(INPUT_PIXELS)})

    def test_coordinates_differ_only_as_intended(self):
        """最適化座標は毎回同じ、ランダム座標は試行ごとに変わる。"""
        _, _, pixels, _ = self._run()
        optimized = {name: value for name, value in pixels.items()
                     if name.startswith("optimized")}
        randoms = {name: value for name, value in pixels.items()
                   if name.startswith("random")}
        self.assertEqual(len(set(optimized.values())), 1)
        self.assertEqual(set(optimized.values()).pop(), tuple(sorted(RECOMMENDED)))
        self.assertEqual(len(set(randoms.values())), len(randoms))

    def test_summary_reports_paired_difference_and_standard_error(self):
        """対応のある差と標準誤差が集計され、Excel用CSVが出る。"""
        _, summary, _, excel = self._run()
        self.assertIn("最適化座標:", summary)
        self.assertIn("ランダム座標:", summary)
        self.assertIn("対応のある差", summary)
        self.assertIn("標準誤差", summary)
        self.assertEqual(
            sorted(excel),
            ["comparison_class.csv", "comparison_difference.csv",
             "comparison_summary.csv", "comparison_trials.csv"],
        )
        self.assertEqual([row["条件"] for row in excel["comparison_summary.csv"]],
                         ["最適化座標", "ランダム座標"])
        self.assertEqual({row["環境"] for row in excel["comparison_summary.csv"]}, {"sim"})
        self.assertEqual([row["試行"] for row in excel["comparison_trials.csv"]],
                         [str(i) for i in config.COMPARISON_TRIALS[:2]])
        self.assertEqual(len(excel["comparison_class.csv"]), NUM_CLASSES)

    def test_too_many_repeats_are_rejected(self):
        """回数が比較用の試行の数を超えたら実行を拒否する。"""
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with patched_sim_config(root / "results", root / "tm"):
                args = SimpleNamespace(
                    pixel_optimization_results=root / "opt", mode=None,
                    repeats=len(config.COMPARISON_TRIALS) + 1, resume=None)
                with self.assertRaises(ValueError):
                    compare_pixel_coordinates.main(args, root / "cmp")


class CoordinateComparisonResumeTest(unittest.TestCase):
    def test_resume_skips_finished_runs(self):
        """途中で止まった比較を再開すると、済んだ学習を繰り返さずに最後まで進む。"""
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with patched_sim_config(root / "results", root / "tm"):
                (root / "tm").mkdir(parents=True)
                optimization_dir = write_optimization_log(root / "results" / "opt")
                comparison_dir = compare_pixel_coordinates.create_comparison_dir()
                args = SimpleNamespace(pixel_optimization_results=optimization_dir,
                                       mode=None, repeats=2, resume=None)
                original = compare_pixel_coordinates.run_training_experiment
                calls = []

                def stop_after_three(*a, **k):
                    if len(calls) == 3:
                        raise KeyboardInterrupt
                    calls.append(1)
                    return original(*a, **k)

                with mock.patch.object(compare_pixel_coordinates,
                                       "run_training_experiment", stop_after_three):
                    with self.assertRaises(KeyboardInterrupt):
                        compare_pixel_coordinates.main(args, comparison_dir)
                self.assertFalse((comparison_dir / "summary.csv").exists())

                resumed = []

                def count(*a, **k):
                    resumed.append(1)
                    return original(*a, **k)

                args.resume = comparison_dir
                with mock.patch.object(compare_pixel_coordinates,
                                       "run_training_experiment", count):
                    compare_pixel_coordinates.main(args, comparison_dir)
                with (comparison_dir / "summary.csv").open(encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
        self.assertEqual(len(resumed), 1)
        self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
