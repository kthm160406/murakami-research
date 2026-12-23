"""段階1（ピクセル数の最適化）のテスト。

* 範囲の作り方と、要求精度による選び方（偽の評価器で決まった精度を返す）
* 途中で止まっても、済んだ学習を繰り返さずに再開できること
* 範囲を分けて実行した2つの結果を、まとめて選べること（小さなsimで実際に学習）
"""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

PROJECT_DIR = Path(__file__).resolve().parents[2]  # c-SPSA/
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR / "tests"))  # sim_fixture
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "src"))

from lib.mask_evaluators import TrialResult  # noqa: E402
from lib.pixel_count_search import (  # noqa: E402
    pixel_counts,
    run_pixel_counts,
    select_pixel_count,
    summarize_counts,
)
from lib.result_files import read_jsonl  # noqa: E402
from lib.trials import make_trials  # noqa: E402

import search_pixel_count  # noqa: E402
import select_pixel_count as select_script  # noqa: E402
import sim_fixture  # noqa: E402


class FakeEvaluator:
    """ピクセル数で決まる精度から、試行ごとに少しずらした値を返す。"""

    available_pixels = 256

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def evaluate_trial(self, columns, trial, with_test=False):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        accuracy = min(0.95, 0.80 + len(columns) / 400) - 0.002 * trial.index
        return TrialResult(trial.index, accuracy, accuracy - 0.01, "id", 0.0)

    def progress_note(self):
        return ""


def records_for(accuracies_by_count):
    return [
        {"input_pixels": count, "trial_index": index, "validation_accuracy": value,
         "test_accuracy": value}
        for count, values in accuracies_by_count.items()
        for index, value in enumerate(values, start=1)
    ]


class PixelCountLogicTest(unittest.TestCase):
    def test_range_always_includes_the_upper_limit(self):
        self.assertEqual(pixel_counts(4, 60, 8), [4, 12, 20, 28, 36, 44, 52, 60])
        self.assertEqual(pixel_counts(68, 120, 8), [68, 76, 84, 92, 100, 108, 116, 120])
        with self.assertRaises(ValueError):
            pixel_counts(10, 4, 8)

    def test_selects_smallest_count_where_all_trials_meet_requirement(self):
        summaries = summarize_counts(records_for({
            8: [0.80, 0.85], 16: [0.91, 0.89], 24: [0.92, 0.91], 32: [0.93, 0.92],
        }), [1, 2])
        status, selected, blocked_by, _ = select_pixel_count(summaries, 0.90)
        self.assertEqual(status, {8: "不合格", 16: "不合格", 24: "合格", 32: "合格"})
        self.assertEqual((selected, blocked_by), (24, None))

    def test_lucky_small_count_is_not_selected(self):
        """小さい点が偶然合格しても、それより上に不合格があれば選ばない。"""
        summaries = summarize_counts(records_for({
            8: [0.91, 0.92], 16: [0.89, 0.93], 24: [0.92, 0.91],
        }), [1, 2])
        self.assertEqual(select_pixel_count(summaries, 0.90)[1], 24)

    def test_no_selection_when_largest_count_fails(self):
        summaries = summarize_counts(records_for({8: [0.91, 0.92], 16: [0.89, 0.93]}), [1, 2])
        self.assertIsNone(select_pixel_count(summaries, 0.90)[1])

    def test_incomplete_count_blocks_the_decision(self):
        """試行が揃っていない点があると、それより下は決めずに止める。"""
        summaries = summarize_counts(records_for({8: [0.95, 0.95], 16: [0.95], 24: [0.95, 0.95]}),
                                     [1, 2])
        self.assertFalse(summaries[1].complete)
        status, selected, blocked_by, candidate = select_pixel_count(summaries, 0.90)
        self.assertEqual(status[16], "未完了")
        self.assertEqual((selected, blocked_by, candidate), (None, 16, 24))

    def test_incomplete_count_with_a_failing_trial_is_failed(self):
        """揃っていなくても、1試行でも下回っていれば不合格として扱う。"""
        summaries = summarize_counts(records_for({8: [0.95, 0.95], 16: [0.80], 24: [0.95, 0.95]}),
                                     [1, 2])
        status, selected, blocked_by, _ = select_pixel_count(summaries, 0.90)
        self.assertEqual(status[16], "不合格")
        self.assertEqual((selected, blocked_by), (24, None))

    def test_planned_but_missing_count_blocks_the_decision(self):
        """予定していたのに記録が無い点（結果フォルダの渡し忘れなど）でも止める。"""
        summaries = summarize_counts(records_for({8: [0.95, 0.95]}), [1, 2])
        status, selected, blocked_by, _ = select_pixel_count(summaries, 0.90, [8, 16])
        self.assertEqual((status[16], selected, blocked_by), ("未完了", None, 16))


class PixelCountResumeTest(unittest.TestCase):
    def test_resume_skips_finished_runs(self):
        trials = make_trials([1, 2, 3])
        counts = [4, 12]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            interrupted = FakeEvaluator(fail_after=4)
            with self.assertRaises(KeyboardInterrupt):
                run_pixel_counts(interrupted, counts, trials, path)
            self.assertEqual(len(read_jsonl(path)), 4)

            resumed = FakeEvaluator()
            run_pixel_counts(resumed, counts, trials, path)
            self.assertEqual(resumed.calls, 2)
            records = read_jsonl(path)
        self.assertEqual(sorted((r["input_pixels"], r["trial_index"]) for r in records),
                         [(c, t) for c in counts for t in (1, 2, 3)])


class PixelCountScriptTest(unittest.TestCase):
    def test_split_ranges_are_merged_and_selected(self):
        """2台に分けた範囲の結果をまとめ、要求精度でピクセル数を選べる。"""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with sim_fixture.small_sim(root, search_pixel_count, PIXEL_COUNT_TRIALS=(1, 2)):
                dirs = []
                for low, high in ((4, 8), (12, 16)):
                    results_dir = root / f"run_{low}"
                    results_dir.mkdir()
                    args = SimpleNamespace(min=low, max=high, step=4, resume=None, threads=None)
                    search_pixel_count.main(args, results_dir)
                    dirs.append(results_dir)

                output = root / "selection"
                select_script.main(
                    SimpleNamespace(results=dirs, required_accuracy=0.0), output)
                with (output / "excel" / "pixel_count_curve.csv").open(
                        encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
                with (output / "excel" / "pixel_count_trials.csv").open(
                        encoding="utf-8-sig") as handle:
                    trial_header = next(csv.reader(handle))

                # 学習条件が違う結果は、まとめられない。
                other = root / "other"
                other.mkdir()
                with sim_fixture.small_sim(root, search_pixel_count, PIXEL_COUNT_TRIALS=(1, 3)):
                    search_pixel_count.main(
                        SimpleNamespace(min=20, max=20, step=4, resume=None, threads=None),
                        other)
                with self.assertRaises(ValueError):
                    select_script.load_runs([dirs[0], other])

        self.assertEqual([row["ピクセル数"] for row in rows], ["4", "8", "12", "16"])
        self.assertEqual({row["回数"] for row in rows}, {"2"})
        self.assertEqual({row["合格(1/0)"] for row in rows}, {"1"})
        self.assertIn("検証精度_標準誤差[%]", rows[0])
        self.assertEqual(trial_header, ["ピクセル数", "試行1[%]", "試行2[%]"])


if __name__ == "__main__":
    unittest.main()
