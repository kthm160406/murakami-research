"""TPを初期TPに固定したまま、各方式の52画素の冗長さと線形分類の精度を比べる（試行41〜60）。"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); e1 = Path(sys.argv[2]); out = Path(sys.argv[3])
sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.initial_tp_selection import InitialTpSelector, effective_dimension, initial_phase, selection_images
from modules_basic.mask_evaluators import JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.trials import make_trials
train, test = load_mnist()
index_map, *_ = split_search_data(train, test, JointTpSettings.from_config())
sel_images, sel_labels = selection_images(train, index_map, 300)
both, both_labels = selection_images(train, index_map, 600)
held = np.concatenate([np.arange(c*600+300, c*600+600) for c in range(4)])
y_sel, y_held = sel_labels.numpy(), both_labels.numpy()[held]
final = {}
for line in open(e1 / "runs.jsonl", encoding="utf-8"):
    r = json.loads(line); final[(r["method"], r["trial_index"])] = r["validation_accuracy"]
optical = OpticalSystem()
methods = ["random", "fisher_top", "fisher_dist", "fisher_pair", "fisher_mismatch", "mrmr", "lda_greedy"]
rows = []
for trial in make_trials(range(41, 61)):
    selector = InitialTpSelector(optical, sel_images, sel_labels, trial, min_dist=10,
                                 mismatch_seed_offset=10000, batch_size=200)
    f_held = capture_feature_pool(optical, both[held], initial_phase(trial.phase_seed), 200).double().numpy()
    f_sel = selector.features(trial.phase_seed).double().numpy()
    for m in methods:
        cols = selector.select(m, 52).columns.tolist()
        mu, sd = f_sel[:, cols].mean(0), f_sel[:, cols].std(0) + 1e-9
        clf = LogisticRegression(max_iter=3000).fit((f_sel[:, cols]-mu)/sd, y_sel)
        rows.append({"trial": trial.index, "method": m,
                     "eff_dim": effective_dimension(torch.from_numpy(f_held), cols),
                     "linear_heldout": clf.score((f_held[:, cols]-mu)/sd, y_held),
                     "final_val": final.get((m, trial.index))})
    print("trial", trial.index, "done", flush=True)
json.dump(rows, open(out, "w"), indent=1)
print()
for m in methods:
    rs = [r for r in rows if r["method"] == m]
    fv = [r["final_val"] for r in rs if r["final_val"] is not None]
    print(f"{m:16s} 実効次元 {np.mean([r['eff_dim'] for r in rs]):5.1f}  初期TPの線形分類 {100*np.mean([r['linear_heldout'] for r in rs]):5.2f}%  "
          + (f"E1の最終検証精度 {100*np.mean(fv):.2f}%" if fv else "E1の最終検証精度 （学習中）"))
