"""段階1: ピクセル数の探索結果をまとめ、要求精度から最適なピクセル数を決める。

``search_pixel_count.py`` の結果ディレクトリを1つ以上受け取り、記録を合わせて
ピクセル数ごとに集計する。複数のPCで範囲を分けて実行した結果をまとめられる
（学習条件と試行が同じであることを ``settings.json`` で確認する）。

``--required-accuracy`` を指定すると、**全試行の検証精度が要求精度以上** になる
最小のピクセル数を選ぶ。偶然合格した点を選ばないよう、それより大きい
ピクセル数もすべて合格していることを条件にする。試行が揃っていないピクセル数
（実行中・結果フォルダの渡し忘れ）があると、そこで判断を止めて警告する。
指定しなければ、集計表とExcel用CSVだけを出す（要求精度を決めるための下見に使う）::

    uv run python c-SPSA\\scripts\\select_pixel_count.py <結果1> <結果2> --required-accuracy 93.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from modules_basic.execution_log import run_with_log
from modules_basic.pixel_count_search import (
    FAILED,
    PASSED,
    select_pixel_count,
    summarize_counts,
)
from modules_basic.result_files import (
    EXCEL_DIR_NAME,
    format_stats,
    load_settings,
    new_results_dir,
    pct,
    read_jsonl,
    write_excel_csv,
    write_excel_readme,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+",
                        help="search_pixel_count.py の結果ディレクトリ")
    parser.add_argument("--required-accuracy", type=float,
                        help="要求精度[%]。全試行の検証精度がこれ以上なら合格")
    return parser.parse_args(argv)


def load_runs(directories):
    """結果ディレクトリの記録を合わせる。

    学習条件・試行・TMが違えば止める。計算したデバイス（CPU/GPU）が違うときは、
    数値誤差の程度の差しか出ないので警告にとどめる。

    Returns:
        tuple: ``(記録, 試行番号の列, 実行予定だったピクセル数)``
    """
    reference = None
    records = []
    planned = set()
    devices = set()
    for directory in directories:
        settings = load_settings(directory)
        if settings.get("stage") != "pixel_count":
            raise ValueError(f"{directory} はピクセル数の探索結果ではありません")
        devices.add(settings.get("device"))
        conditions = {key: value for key, value in settings.items()
                      if key not in ("pixel_counts", "device")}
        if reference is None:
            reference = conditions
        elif conditions != reference:
            keys = sorted(k for k in set(conditions) | set(reference)
                          if conditions.get(k) != reference.get(k))
            raise ValueError(f"{directory} の学習条件が最初の結果と違います: {keys}")
        runs = read_jsonl(Path(directory) / "runs.jsonl")
        print(f"[DATA] {directory}: ピクセル数 {settings['pixel_counts']}  記録 {len(runs)}件")
        planned.update(settings["pixel_counts"])
        records.extend(runs)
    if len(devices) > 1:
        print(f"[WARN] 計算したデバイスが混ざっています: {sorted(map(str, devices))}。"
              "同じ試行でも数値誤差の分だけ結果がずれます")
    trial_indices = [trial["index"] for trial in reference["trials"]]
    return records, trial_indices, sorted(planned)


def main(args, output_dir):
    records, trial_indices, planned = load_runs(args.results)
    summaries = summarize_counts(records, trial_indices)
    required = None if args.required_accuracy is None else args.required_accuracy / 100
    status, selected, blocked_by, candidate = {}, None, None, None
    if required is not None:
        status, selected, blocked_by, candidate = select_pixel_count(
            summaries, required, planned)

    recorded = {summary.input_pixels for summary in summaries}
    missing = [count for count in planned if count not in recorded]
    print(f"\n[COUNT] 試行 {len(trial_indices)}回 / ピクセル数 {len(summaries)}点"
          f"（{min(planned)}〜{max(planned)}）")
    if missing:
        print(f"[WARN] 予定していたのに記録が1つも無いピクセル数: {missing}")
    if required is not None:
        print(f"[COUNT] 要求精度: {required * 100:.2f}%（全試行の検証精度がこれ以上なら合格）")
    for summary in summaries:
        stats = summary.validation
        line = (f"[COUNT] N={summary.input_pixels:>4}  {stats.n}/{len(trial_indices)}回  "
                f"最低 {stats.min * 100:.2f}%（試行{summary.worst_trial}）  "
                f"検証精度 {format_stats(stats)}")
        if required is not None:
            below = sum(v < required for v in summary.validation_by_trial.values())
            line += f"  要求未満 {below}回  → {status[summary.input_pixels]}"
        elif not summary.complete:
            line += "  （試行が揃っていない）"
        print(line)

    if required is not None:
        if blocked_by is not None:
            print(f"[WARN] N={blocked_by} の試行が揃っていないため、最適なピクセル数を決められません。"
                  "実行を終えてから、もう一度まとめてください"
                  + (f"（それより大きい範囲では N={candidate} まで合格）" if candidate else ""))
        elif selected is None:
            print("[WARN] 最大のピクセル数でも要求精度を満たしていません。"
                  "範囲を広げて search_pixel_count.py を実行し、結果を追加してください")
        else:
            print(f"推奨ピクセル数: {selected}")

    write_tables(output_dir / EXCEL_DIR_NAME, summaries, trial_indices, required, status)


def write_tables(excel_dir, summaries, trial_indices, required, status):
    """Excelでグラフにしやすいピクセル数ごとの表を書く。合否は合格1・不合格0・未完了は空。"""
    curve_rows = []
    for summary in summaries:
        val = summary.validation
        test = summary.test
        state = status.get(summary.input_pixels)
        flag = {PASSED: True, FAILED: False}.get(state)
        curve_rows.append([
            summary.input_pixels, val.n,
            pct(val.mean), pct(val.sd), pct(val.se),
            pct(val.min), pct(summary.third_lowest), pct(val.max),
            pct(required), None if flag is None else int(flag),
            pct(test.mean) if test else None,
            pct(test.sd) if test else None,
            pct(test.se) if test else None,
        ])
    write_excel_csv(excel_dir / "pixel_count_curve.csv", [
        "ピクセル数", "回数",
        "検証精度_平均[%]", "検証精度_標準偏差[%]", "検証精度_標準誤差[%]",
        "検証精度_最低値[%]", "検証精度_下から3番目[%]", "検証精度_最高値[%]",
        "要求精度[%]", "合格(1/0)",
        "テスト精度_平均[%]", "テスト精度_標準偏差[%]", "テスト精度_標準誤差[%]",
    ], curve_rows)
    write_excel_csv(
        excel_dir / "pixel_count_trials.csv",
        ["ピクセル数"] + [f"試行{index}[%]" for index in trial_indices],
        [
            [s.input_pixels] + [pct(s.validation_by_trial.get(i)) for i in trial_indices]
            for s in summaries
        ],
    )
    write_excel_readme(excel_dir, [
        ("pixel_count_curve.csv",
         "ピクセル数ごとの検証精度（平均・標準偏差・標準誤差・最低値など）、要求精度と合否、テスト精度",
         "散布図（直線）。平均に標準誤差の誤差範囲を付け、最低値と要求精度を重ねる"),
        ("pixel_count_trials.csv",
         "ピクセル数ごとの全試行の検証精度（1列1試行）",
         "散布図（マーカーのみ）で全試行の点を重ねる"),
    ])


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.required_accuracy is not None and not 0 < arguments.required_accuracy <= 100:
        raise SystemExit("--required-accuracy は 0〜100 の%で指定してください")
    directory = new_results_dir("pixel_count_selection")
    raise SystemExit(run_with_log(lambda: main(arguments, directory),
                                  directory / "execution_log.txt"))
