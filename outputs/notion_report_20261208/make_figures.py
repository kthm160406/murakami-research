"""Notion報告用の図を c-SPSA/results から作る。

実行（リポジトリルートで）:
    uv run python outputs/notion_report_20261208/make_figures.py
"""
import csv
import glob
import json
import shutil
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "c-SPSA" / "results"
OUT = Path(__file__).resolve().parent

SEARCH = RESULTS / "coordinate_search_Nslm128_Nccd128_20261102_155459_914244"
COMP_SIM = RESULTS / "coordinate_comparison_Nslm128_Nccd128_20261205_233843_457283"
COMP_REAL = RESULTS / "coordinate_comparison_Nslm128_Nccd128_20261119_233540_311728"
SEARCH_TRIALS = {1, 2, 3}

# 色（2系列: 最適化=青, ランダム=橙）と文字・罫線
OPT = "#257de0"
RND = "#f47230"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
REF = "#9c9c9c"
BAND = "#f2f2f2"

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic"],
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.facecolor": "white",
})

DOT = dict(markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)


def mean_se(v):
    return st.mean(v), st.stdev(v) / len(v) ** 0.5


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("saved", OUT / name)


# ------------------------------------------------------------------
# 図1 段階1: ピクセル数と検証精度
# ------------------------------------------------------------------
def fig_pixel_count():
    rows = [json.loads(line)
            for f in glob.glob(str(RESULTS / "pixel_count_search_*" / "runs.jsonl"))
            for line in open(f, encoding="utf-8")]
    by_n = {}
    for r in rows:
        by_n.setdefault(r["input_pixels"], []).append(r["validation_accuracy"] * 100)
    ns = sorted(n for n in by_n if n >= 12)
    mean = [st.mean(by_n[n]) for n in ns]
    low = [min(by_n[n]) for n in ns]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axhline(95, color=REF, lw=1.2, zorder=1)
    ax.text(121, 95.12, "要求精度 95%", color=TEXT2, ha="right", va="bottom", fontsize=10)
    ax.axvline(52, color=REF, lw=1.2, zorder=1)
    ax.plot(ns, mean, "-o", color=OPT, lw=2, label="検証精度の平均（30試行）", **DOT)
    ax.plot(ns, low, "-o", color=RND, lw=2, label="30試行の中の最低値", **DOT)
    i = ns.index(52)
    ax.annotate(f"N=52：最低値 {low[i]:.2f}%\n（すべての試行が95%以上になる最小のN）",
                xy=(52, low[i]), xytext=(54, 91.6), color=TEXT, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8, relpos=(0, 1)))
    ax.set_xlim(8, 124)
    ax.set_ylim(88.5, 98.5)
    ax.set_xticks([12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100, 108, 120])
    ax.set_xlabel("MLPに入力するCCDピクセル数 N")
    ax.set_ylabel("検証精度 [%]")
    ax.set_title("段階1：ピクセル数ごとの検証精度（座標はランダム、各N 30試行）")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
    save(fig, "fig1_pixel_count.png")


# ------------------------------------------------------------------
# 図2 段階2: 探索中の評価値と、未使用試行での検証精度
# ------------------------------------------------------------------
def fig_search_vs_final():
    cand = list(csv.DictReader(open(SEARCH / "excel" / "final_candidates.csv", encoding="utf-8-sig")))
    rank = [int(c["順位"]) for c in cand]
    search = [float(c["探索中の評価値[%]"]) for c in cand]
    final = [float(c["検証精度_平均[%]"]) for c in cand]
    final_se = [float(c["検証精度_標準誤差[%]"]) for c in cand]
    adopted = [int(c["採用(1/0)"]) for c in cand].index(1)

    rows = [json.loads(line)
            for f in glob.glob(str(RESULTS / "pixel_count_search_*" / "runs.jsonl"))
            for line in open(f, encoding="utf-8")]
    base = st.mean(r["validation_accuracy"] * 100 for r in rows if r["input_pixels"] == 52)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axhline(base, color=REF, lw=1.2, zorder=1)
    ax.text(0.5, 95.33, f"灰色の横線＝ランダムに選んだ52画素の平均 {base:.2f}%（段階1、30試行）",
            color=TEXT2, ha="left", va="bottom", fontsize=10)
    for x, a, b in zip(rank, search, final):
        ax.plot([x, x], [b, a], color=GRID, lw=2, zorder=1)
    ax.plot(rank, search, "o", color=OPT, label="探索中の評価値（探索に使った試行1〜3）", **DOT)
    ax.errorbar(rank, final, yerr=final_se, fmt="o", color=RND, ecolor=RND, elinewidth=1.5,
                capsize=0, label="未使用の試行31〜40での検証精度（平均 ± 標準誤差）", **DOT)
    ax.annotate("採用", xy=(rank[adopted], final[adopted] + final_se[adopted]),
                xytext=(rank[adopted], 96.55), ha="center", color=TEXT, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xticks(rank)
    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(95.25, 98.0)
    ax.set_xlabel("候補マスク（探索中の評価値の順位）")
    ax.set_ylabel("精度 [%]")
    ax.set_title("段階2：探索中は97.3〜97.5%でも、未使用の試行では約96%に下がる")
    ax.legend(loc="upper right", ncol=1)
    save(fig, "fig2_search_vs_final.png")


# ------------------------------------------------------------------
# 図3 段階3: 試行ごとの比較（sim / 実機）
# ------------------------------------------------------------------
def load_comparison(path):
    rows = list(csv.DictReader(open(path / "summary.csv", encoding="utf-8-sig")))
    by = {}
    for r in rows:
        by.setdefault(int(r["trial_index"]), {})[r["condition"]] = r
    trials = sorted(by)
    acc = {c: [float(by[t][c]["test_accuracy"]) for t in trials] for c in ("optimized", "random")}
    return trials, acc, by


def paired_panel(ax, trials, acc, title, highlight=()):
    xs = list(range(len(trials)))
    for x, t in zip(xs, trials):
        if t in highlight:
            ax.axvspan(x - 0.42, x + 0.42, color=BAND, zorder=0, lw=0)
    for x, a, b in zip(xs, acc["optimized"], acc["random"]):
        ax.plot([x, x], [a, b], color=GRID, lw=2, zorder=1)
    ax.plot(xs, acc["optimized"], "o", color=OPT, label="最適化座標", **DOT)
    ax.plot(xs, acc["random"], "o", color=RND, label="ランダム座標", **DOT)
    ax.set_xticks(xs, [str(t) for t in trials])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xlabel("試行番号（初期TP・学習の乱数を2条件でそろえる）")
    ax.set_ylabel("テスト精度 [%]")
    d = [a - b for a, b in zip(acc["optimized"], acc["random"])]
    m, se = mean_se(d)
    win = sum(x > 0 for x in d)
    ax.set_title(title, pad=44)
    sub = (f"平均：最適化 {st.mean(acc['optimized']):.2f}%  /  ランダム {st.mean(acc['random']):.2f}%\n"
           f"同じ試行どうしの差 {m:+.2f} ± {se:.2f}pt（標準誤差）  /  最適化が上回った試行 {win}/{len(d)}")
    ax.text(0, 1.02, sub.replace("-", "−"), transform=ax.transAxes, color=TEXT2,
            fontsize=10, va="bottom", linespacing=1.5)


def fig_comparison():
    t_sim, a_sim, _ = load_comparison(COMP_SIM)
    t_real, a_real, _ = load_comparison(COMP_REAL)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8),
                                   gridspec_kw=dict(width_ratios=[10, 6], wspace=0.22))
    paired_panel(ax1, t_sim, a_sim, "段階3（sim）：10試行", highlight=SEARCH_TRIALS)
    ax1.set_ylim(95.5, 97.4)
    ax1.text(1.55, 95.56, "灰色の帯＝探索に使った試行（1・3）", color=TEXT2, fontsize=10, ha="left", va="bottom")
    paired_panel(ax2, t_real, a_real, "段階3（実機）：5試行")
    ax2.set_ylim(76, 94)
    fig.suptitle("段階3：最適化座標とランダム座標のテスト精度", x=0.125, y=1.13, ha="left",
                 fontsize=14, fontweight="bold", color=TEXT)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.9, 1.15))
    save(fig, "fig3_comparison.png")


# ------------------------------------------------------------------
# 図4 実機のクラス別テスト精度
# ------------------------------------------------------------------
def fig_real_class():
    _, _, by = load_comparison(COMP_REAL)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    w = 0.24
    for k, (cond, color, label) in enumerate(
            (("optimized", OPT, "最適化座標"), ("random", RND, "ランダム座標"))):
        means, ses = [], []
        for c in range(4):
            v = [float(by[t][cond][f"class_{c}_accuracy"]) for t in by]
            m, se = mean_se(v)
            means.append(m)
            ses.append(se)
        xs = [c + (k - 0.5) * (w + 0.04) for c in range(4)]
        ax.bar(xs, means, width=w, color=color, label=label, zorder=2)
        ax.errorbar(xs, means, yerr=ses, fmt="none", ecolor=TEXT2, elinewidth=1.2, zorder=3)
        for x, m, se in zip(xs, means, ses):
            ax.text(x, m + se + 1.0, f"{m:.1f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.set_xticks(range(4), [f"数字 {c}" for c in range(4)])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("テスト精度 [%]（5試行の平均 ± 標準誤差）")
    ax.set_title("実機：最適化座標は数字3の精度が低い")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.13))
    save(fig, "fig4_real_class.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_pixel_count()
    fig_search_vs_final()
    fig_comparison()
    fig_real_class()
    src = COMP_SIM / "optimized_01" / "selected_pixels.png"
    shutil.copyfile(src, OUT / "fig5_selected_pixels.png")
    print("copied", OUT / "fig5_selected_pixels.png")
