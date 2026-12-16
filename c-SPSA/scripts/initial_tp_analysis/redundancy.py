"""試行1・3の初期TPで、各方式の52画素どうしの相関（画像をまたいだ強度の相関）を見る。"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); run = Path(sys.argv[2])
sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np, torch
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.initial_tp_selection import initial_phase, selection_images
from modules_basic.mask_evaluators import JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.trials import make_trials
from sklearn.linear_model import LogisticRegression
train, test = load_mnist()
index_map, *_ = split_search_data(train, test, JointTpSettings.from_config())
images, labels = selection_images(train, index_map, 600)  # 前半300枚で学習、後半300枚で評価
y = labels.numpy()
fit = np.concatenate([np.arange(c*600, c*600+300) for c in range(4)])
held = np.concatenate([np.arange(c*600+300, c*600+600) for c in range(4)])
optical = OpticalSystem()
records = {(r["method"], r["trial_index"]): r for r in map(json.loads, open(run / "runs.jsonl", encoding="utf-8"))}
for trial in make_trials([1, 3]):
    f = capture_feature_pool(optical, images, initial_phase(trial.phase_seed), 200).double().numpy()
    print(f"試行{trial.index}")
    for method in ("random", "optimized", "fisher_top", "fisher_dist"):
        cols = records[(method, trial.index)]["columns"]
        x = f[:, cols]
        c = np.corrcoef(x.T); off = np.abs(c[~np.eye(len(cols), dtype=bool)])
        # 52画素の強度の、実効的な次元数（主成分の固有値の参加率）
        ev = np.linalg.eigvalsh(np.cov(((x - x.mean(0)) / x.std(0)).T))
        dim = ev.sum() ** 2 / (ev ** 2).sum()
        xs = (x - x[fit].mean(0)) / x[fit].std(0)
        acc = LogisticRegression(max_iter=3000).fit(xs[fit], y[fit]).score(xs[held], y[held])
        print(f"  {method:12s} 画素間の|相関| 平均 {off.mean():.3f}  実効次元 {dim:5.1f}/52  "
              f"初期TPのまま線形分類(別の画像で評価) {acc*100:.1f}%  "
              f"最終の検証精度 {records[(method, trial.index)]['validation_accuracy']*100:.2f}%")
