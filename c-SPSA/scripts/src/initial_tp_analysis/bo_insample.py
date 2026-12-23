"""BO の採用マスクと、探索の絞り込み段階のランダムマスク（6302個）を、
探索に使った初期TP 3通り（試行1〜3）での検証精度で比べる。新たな学習はしない。

使い方: uv run python bo_insample.py <c-SPSA のルート>
"""
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])
d = root / "results" / "02_coordinate_search" / "coordinate_search_Nslm128_Nccd128_20261102_155459_914244"
out = root / "results" / "05_initial_tp_selection" / "initial_tp_analysis_20261216" / "bo_insample.json"

log = (d / "execution_log.txt").read_text(encoding="utf-8")
line = next(l for l in log.splitlines() if l.startswith("config貼り付け用: MLP_PIXEL_INDICES"))
adopted = tuple(sorted(eval(line.split("=", 1)[1])))

screening, hits = [], []
for l in open(d / "evaluations.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["phase"].startswith("絞り込み"):
        screening.append(r["trial_accuracies"])
    if tuple(sorted(r["key"])) == adopted:
        hits.append(r)

means = [st.mean(t) * 100 for t in screening]
a = hits[0]
adopted_mean = a["validation_accuracy"] * 100
result = {
    "search_dir": d.name,
    "trials": [1, 2, 3],
    "random_screening": {
        "n_masks": len(screening),
        "mean": st.mean(means), "sd": st.stdev(means), "max": max(means),
        "per_tp_mean": [st.mean(t[k] for t in screening) * 100 for k in range(3)],
    },
    "adopted": {
        "phase": a["phase"], "mean": adopted_mean,
        "per_tp": [x * 100 for x in a["trial_accuracies"]],
        "percentile_vs_random": sum(m < adopted_mean for m in means) / len(means) * 100,
    },
    "diff_adopted_minus_random_mean": adopted_mean - st.mean(means),
}
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
