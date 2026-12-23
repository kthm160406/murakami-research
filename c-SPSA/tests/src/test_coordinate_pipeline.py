"""段階2（座標の最適化）のテスト。

* 偽の評価器（画素ごとの効果の和）で、絞り込みから最終確認までが動くこと
* 途中で止めて再開しても、止めなかった場合と同じ順番・同じ結果になること
* 絞り込みは1回だけで、同じマスクを二度学習しないこと
* 小さなsimでスクリプトが最後まで動き、結果を比較スクリプトが読めること
"""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]  # c-SPSA/
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR / "tests"))  # sim_fixture
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "src"))

from lib import config  # noqa: E402
from lib.execution_log import run_with_log  # noqa: E402
from lib.coordinate_search_pipeline import (  # noqa: E402
    PipelineSettings,
    run_coordinate_pipeline,
)
from lib.mask_evaluators import TrialResult  # noqa: E402
from lib.optimization_result import load_pixel_optimization_result  # noqa: E402
from lib.result_files import read_jsonl  # noqa: E402
from lib.trials import make_trials  # noqa: E402

import search_pixel_coordinates  # noqa: E402
import sim_fixture  # noqa: E402

CCD = 16
INPUT_PIXELS = 8

SETTINGS = PipelineSettings(
    screen_appearances=2, candidate_pool=32, screen_seed=1, elite_fraction=0.2,
    prior_mix=0.6, bo_evaluations=12, bo_initial_ratio=(1, 2), bo_run_seeds=(11, 12),
    ucb_beta=1.5, proposal_pool=16, rebo_top_per_run=3, rebo_evaluations=6,
    rebo_seed=99, final_top_masks=3,
)


class FakeEvaluator:
    """精度 = 基準値 + 選んだ画素の効果の和 + 試行ごとの小さなずれ。"""

    available_pixels = CCD * CCD

    def __init__(self, fail_after=None):
        self.effects = np.random.default_rng(0).normal(0, 0.01, self.available_pixels)
        self.calls = []
        self.fail_after = fail_after

    def evaluate_trial(self, columns, trial, with_test=False):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise KeyboardInterrupt
        self.calls.append((tuple(columns), trial.index))
        accuracy = 0.8 + float(self.effects[list(columns)].sum()) + 0.001 * trial.index
        return TrialResult(trial.index, accuracy, accuracy - 0.01 if with_test else None,
                           "id", 0.0)

    def progress_note(self):
        return ""


def run(directory, evaluator):
    with mock.patch.object(config, "CCD_SIZE", CCD), mock.patch.object(config, "NUM_CLASSES", 2):
        return run_coordinate_pipeline(
            evaluator, INPUT_PIXELS, SETTINGS, make_trials([1, 2]), make_trials([31, 32]),
            Path(directory),
        )


class CoordinatePipelineTest(unittest.TestCase):
    def test_pipeline_runs_to_the_end_without_duplicate_training(self):
        with TemporaryDirectory() as directory:
            evaluator = FakeEvaluator()
            columns = run(directory, evaluator)
            root = Path(directory)
            evaluations = read_jsonl(root / "evaluations.jsonl")
            runs = [[tuple(r["key"]) for r in read_jsonl(root / f"bo_run_{n}.jsonl")]
                    for n in (1, 2)]
            excel = sorted(path.name for path in (root / "excel").glob("*.csv"))
            with (root / "excel" / "bo_progress.csv").open(encoding="utf-8-sig") as handle:
                progress = list(csv.DictReader(handle))

        self.assertEqual(len(columns), INPUT_PIXELS)
        # 探索中の学習（2試行ずつ）と最終確認（3マスク×2試行）以外に学習しない。
        self.assertEqual(len(evaluator.calls), 2 * len(evaluations) + 3 * 2)
        self.assertEqual(len({r["phase"] for r in evaluations
                              if r["phase"].startswith("絞り込み")}), 2 * CCD * CCD // INPUT_PIXELS)
        self.assertNotEqual(runs[0], runs[1])  # シードが違えば探索の道筋が変わる
        self.assertEqual(excel, ["bo_progress.csv", "final_candidates.csv", "pixel_selection_map.csv",
                                 "run_best.csv", "run_overlap.csv", "screening_distribution.csv"])
        best = [float(row["BO1_それまでの最良[%]"]) for row in progress if row["BO1_それまでの最良[%]"]]
        self.assertEqual(best, sorted(best))

    def test_resume_gives_the_same_result(self):
        with TemporaryDirectory() as straight, TemporaryDirectory() as resumed:
            expected = run(straight, FakeEvaluator())
            # 2回目のベイズ最適化の途中で止める。
            with self.assertRaises(KeyboardInterrupt):
                run(resumed, FakeEvaluator(fail_after=2 * (64 + 12 + 5)))
            actual = run(resumed, FakeEvaluator())
            orders = [[r["key"] for r in read_jsonl(Path(d) / "bo_run_2.jsonl")]
                      for d in (straight, resumed)]
            rebo = [[r["key"] for r in read_jsonl(Path(d) / "rebo.jsonl")]
                    for d in (straight, resumed)]
        self.assertEqual(actual, expected)
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(rebo[0], rebo[1])


class PipelineSettingsTest(unittest.TestCase):
    def test_invalid_settings_are_rejected(self):
        from dataclasses import replace

        with mock.patch.object(config, "NUM_CLASSES", 2):
            SETTINGS.validate(CCD * CCD, INPUT_PIXELS)
            for change in ({"bo_initial_ratio": (0, 5)}, {"final_top_masks": 0},
                           {"bo_run_seeds": ()}, {"candidate_pool": INPUT_PIXELS}):
                with self.assertRaises(ValueError):
                    replace(SETTINGS, **change).validate(CCD * CCD, INPUT_PIXELS)


class CoordinateScriptTest(unittest.TestCase):
    def test_logged_run_is_readable_by_comparison(self):
        overrides = dict(
            COORD_SCREEN_APPEARANCES=1, COORD_CANDIDATE_POOL=16, COORD_BO_EVALUATIONS=3,
            COORD_BO_INITIAL_RATIO=(1, 2), COORD_BO_RUN_SEEDS=(5, 6), COORD_REBO_TOP_PER_RUN=2,
            COORD_REBO_EVALUATIONS=2, COORD_FINAL_TOP_MASKS=2, COORD_EVAL_TRIALS=(1, 2),
            COORD_FINAL_TRIALS=(31, 32), PIXEL_COORD_PROPOSAL_POOL_SIZE=8,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            results_dir = root / "coord"
            results_dir.mkdir()
            with sim_fixture.small_sim(root, search_pixel_coordinates, **overrides):
                args = SimpleNamespace(input_pixels=4, resume=None, threads=None)
                code = run_with_log(lambda: search_pixel_coordinates.main(args, results_dir),
                                    results_dir / "execution_log.txt")
                self.assertEqual(code, 0)
                recommendation = load_pixel_optimization_result(results_dir)
                # 再開しても最後まで済んでいるので、追加の学習なしで同じ推奨になる。
                resume = SimpleNamespace(input_pixels=None, resume=results_dir, threads=None)
                code = run_with_log(lambda: search_pixel_coordinates.main(resume, results_dir),
                                    results_dir / "execution_log.txt", append=True)
                self.assertEqual(code, 0)
                again = load_pixel_optimization_result(results_dir)
        self.assertEqual(recommendation.input_pixels, 4)
        self.assertIsNone(recommendation.source_run)
        self.assertEqual(again.pixel_indices, recommendation.pixel_indices)


if __name__ == "__main__":
    unittest.main()
