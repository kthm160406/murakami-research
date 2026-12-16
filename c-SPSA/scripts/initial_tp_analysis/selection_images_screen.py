"""lda_greedy の選択に使う画像数を変え、TP固定で別の画像に対する線形分類精度と実効次元を比べる（試行81〜100）。"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from modules_basic.datasets import load_mnist, split_search_data, subset_with_offset
from modules_basic.initial_tp_selection import effective_dimension, initial_phase, select_lda_greedy
from modules_basic.mask_evaluators import JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.trials import make_trials
train, test = load_mnist()
index_map, *_ = split_search_data(train, test, JointTpSettings.from_config())
sel_images, sel_labels = subset_with_offset(train, index_map, 0, 3000)          # 先頭3000枚/クラス
fit_images, fit_labels = subset_with_offset(train, index_map, 3000, 600)       # 分類器の学習用
eval_images, eval_labels = subset_with_offset(train, index_map, 3600, 600)     # 評価用
optical = OpticalSystem()
sizes = (100, 300, 1000, 3000)
rows = []
for trial in make_trials(range(81, 101)):
    phase = initial_phase(trial.phase_seed)
    f_sel = capture_feature_pool(optical, sel_images, phase, 200)
    f_fit = capture_feature_pool(optical, fit_images, phase, 200).double().numpy()
    f_eval = capture_feature_pool(optical, eval_images, phase, 200).double().numpy()
    picks = {}
    for n in sizes:
        idx = torch.cat([torch.arange(c*3000, c*3000+n) for c in range(4)])
        cols = select_lda_greedy(f_sel[idx], sel_labels[idx], 52).tolist()
        picks[n] = cols
        mu, sd = f_fit[:, cols].mean(0), f_fit[:, cols].std(0) + 1e-9
        clf = LogisticRegression(max_iter=5000).fit((f_fit[:, cols]-mu)/sd, fit_labels.numpy())
        rows.append({"trial": trial.index, "n": n,
                     "acc": clf.score((f_eval[:, cols]-mu)/sd, eval_labels.numpy()),
                     "eff_dim": effective_dimension(torch.from_numpy(f_eval), cols),
                     "overlap_with_3000": None})
    for r in rows[-len(sizes):]:
        r["overlap_with_3000"] = len(set(picks[r["n"]]) & set(picks[3000]))
    print("trial", trial.index, [round(r["acc"]*100, 2) for r in rows[-len(sizes):]], flush=True)
json.dump(rows, open(out, "w"), indent=1)
print()
for n in sizes:
    rs = [r for r in rows if r["n"] == n]
    print(f"{n:5d}枚/クラス: 別画像での線形分類 {100*np.mean([r['acc'] for r in rs]):.2f}%  実効次元 {np.mean([r['eff_dim'] for r in rs]):.1f}  3000枚の選択との重なり {np.mean([r['overlap_with_3000'] for r in rs]):.1f}/52")
base = {r["trial"]: r["acc"] for r in rows if r["n"] == 300}
for n in sizes:
    d = [100*(r["acc"]-base[r["trial"]]) for r in rows if r["n"] == n]
    print(f"  {n}枚 − 300枚: {np.mean(d):+.2f}ポイント (標準誤差 {np.std(d, ddof=1)/np.sqrt(len(d)):.2f})  上回った {sum(x>0 for x in d)}/{len(d)}")
