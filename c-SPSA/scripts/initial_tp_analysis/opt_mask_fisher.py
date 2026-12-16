"""最適化座標・ランダム座標の、初期TPでのクラス間強度差（Fisher比）を全画素と比べる。"""
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np, torch
from itertools import combinations
from modules_basic import config
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.initial_tp_selection import initial_phase, selection_images
from modules_basic.mask_evaluators import JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.optimization_result import load_pixel_optimization_result
from modules_basic.pixel_optimization import capture_feature_pool, subset_columns
from modules_basic.trials import make_trials

res = root / "c-SPSA/results"
opt = np.array(load_pixel_optimization_result(res / "coordinate_search_Nslm128_Nccd128_20261102_155459_914244").pixel_indices)
# 実績：試行ごとのテスト精度の差（最適化 − ランダム）
diff = {}
for d in ["coordinate_comparison_Nslm128_Nccd128_20261205_233843_457283",
          "coordinate_comparison_Nslm128_Nccd128_20261211_172220_756608"]:
    rows = list(csv.DictReader(open(res / d / "summary.csv", encoding="utf-8")))
    acc = {(r["condition"], int(r["trial_index"])): float(r["test_accuracy"]) for r in rows}
    for (c, t), v in acc.items():
        if c == "optimized" and ("random", t) in acc:
            diff[t] = v - acc[("random", t)]
trial_ids = [1, 2, 3] + sorted(t for t in diff if t not in (1, 3))

train, test = load_mnist()
index_map, *_ = split_search_data(train, test, JointTpSettings.from_config())
images, labels = selection_images(train, index_map, 300)
optical = OpticalSystem()
n_all = config.CCD_SIZE ** 2
pairs = list(combinations(range(config.NUM_CLASSES), 2))
records = []
for trial in make_trials(trial_ids):
    f = capture_feature_pool(optical, images, initial_phase(trial.phase_seed), 200).double()
    mu = torch.stack([f[labels == c].mean(0) for c in range(4)])
    var = torch.stack([f[labels == c].var(0, unbiased=False) for c in range(4)])
    between = sum((mu[i] - mu[j]) ** 2 for i, j in pairs)
    fisher = (between / (var.sum(0) + 1e-8)).numpy()
    between = between.numpy()
    # クラス3と他クラスの組だけの点数（数字3が弱かった件）
    f3 = sum(((mu[i] - mu[3]) ** 2 / (var[i] + var[3] + 1e-8)) for i in range(3)).numpy()
    rnd = subset_columns(n_all, 52, trial.pixel_seed).numpy()
    def pct_rank(score, idx):  # 全画素の中での百分位（100が最上位）
        order = score.argsort().argsort()
        return 100 * order[idx] / (n_all - 1)
    rec = {"trial": trial.index, "observed_diff": diff.get(trial.index),
           "all_F_mean": fisher.mean(), "all_F_median": float(np.median(fisher)),
           "all_between_mean": between.mean()}
    top1 = np.argsort(-fisher)[: n_all // 100]
    for name, idx in (("opt", opt), ("rnd", rnd)):
        rec[f"{name}_F_mean"] = fisher[idx].mean()
        rec[f"{name}_F_median"] = float(np.median(fisher[idx]))
        rec[f"{name}_F_ratio"] = fisher[idx].mean() / fisher.mean()
        rec[f"{name}_between_ratio"] = between[idx].mean() / between.mean()
        rec[f"{name}_pct_mean"] = pct_rank(fisher, idx).mean()
        rec[f"{name}_in_top1pct"] = int(np.isin(idx, top1).sum())
        rec[f"{name}_in_top10pct"] = int((pct_rank(fisher, idx) >= 90).sum())
        rec[f"{name}_F3_ratio"] = f3[idx].mean() / f3.mean()
    records.append(rec)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, ensure_ascii=False), flush=True)
json.dump(records, open(out, "w"), default=float, indent=1)
