"""初期TPのまま（TP固定・MLPなし）の線形分類で、random と lda_greedy を比べる（30画素）。

10クラス（数字0〜9）と、参考の4クラス（0〜3）を同じ手順で測る。

画像（MNIST 訓練データから、検証用の各クラス末尾980枚を除いた残り）：
  画素選び   各クラス先頭  0〜 299枚（300枚/クラス、これまでと同じ）
  分類器学習 各クラス    3000〜3599枚（600枚/クラス）
  評価       各クラス    3600〜4199枚（600枚/クラス）

使い方: uv run python linear_10class.py <リポジトリの根> <出力json> [試行 例 81-100] [画素数]
"""
import json, sys, time
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
first, last = map(int, (sys.argv[3] if len(sys.argv) > 3 else "81-100").split("-"))
n_pixels = int(sys.argv[4]) if len(sys.argv) > 4 else 30
sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from modules_basic import config
from modules_basic.datasets import indices_by_class, load_mnist, subset_with_offset
from modules_basic.initial_tp_selection import InitialTpSelector, effective_dimension, initial_phase
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.trials import make_trials

VALIDATION_PER_CLASS = config.PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS   # 980
METHODS = ("random", "lda_greedy")
train, _ = load_mnist()
optical = OpticalSystem()


def capture_columns(images, phase, cols, chunk=1000):
    """全画素を一度に持たないよう、分けて撮影して必要な列だけ残す。"""
    parts = [capture_feature_pool(optical, images[i:i + chunk], phase, 200)[:, cols]
             for i in range(0, len(images), chunk)]
    return torch.cat(parts).double().numpy()


rows = []
for n_classes in (10, 4):
    config.NUM_CLASSES = n_classes
    full = indices_by_class(train)
    index_map = {c: v[:len(v) - VALIDATION_PER_CLASS] for c, v in full.items()}
    sel_images, sel_labels = subset_with_offset(train, index_map, 0, 300)
    fit_images, fit_labels = subset_with_offset(train, index_map, 3000, 600)
    eval_images, eval_labels = subset_with_offset(train, index_map, 3600, 600)
    for trial in make_trials(range(first, last + 1)):
        started = time.perf_counter()
        phase = initial_phase(trial.phase_seed)
        selector = InitialTpSelector(optical, sel_images, sel_labels, trial, min_dist=10,
                                     mismatch_seed_offset=10000, batch_size=200)
        chosen = {m: selector.select(m, n_pixels).columns.tolist() for m in METHODS}
        union = sorted(set(sum(chosen.values(), [])))
        pos = {c: i for i, c in enumerate(union)}
        f_fit = capture_columns(fit_images, phase, union)
        f_eval = capture_columns(eval_images, phase, union)
        for m in METHODS:
            idx = [pos[c] for c in chosen[m]]
            mu, sd = f_fit[:, idx].mean(0), f_fit[:, idx].std(0) + 1e-9
            clf = LogisticRegression(max_iter=5000).fit((f_fit[:, idx] - mu) / sd, fit_labels.numpy())
            pred = clf.predict((f_eval[:, idx] - mu) / sd)
            y = eval_labels.numpy()
            rows.append({
                "classes": n_classes, "trial": trial.index, "method": m, "pixels": n_pixels,
                "acc": float((pred == y).mean()),
                "class_acc": [float((pred[y == c] == c).mean()) for c in range(n_classes)],
                "eff_dim": effective_dimension(selector.features(trial.phase_seed), chosen[m]),
                "iterations": int(clf.n_iter_[0]),
                "columns": chosen[m],
            })
        r, l = rows[-2]["acc"], rows[-1]["acc"]
        print(f"{n_classes}クラス 試行{trial.index}: random {100*r:.2f}%  lda_greedy {100*l:.2f}%  "
              f"差 {100*(l-r):+.2f}  ({time.perf_counter()-started:.0f}秒)", flush=True)
    json.dump(rows, open(out, "w"), indent=1)

print()
for n_classes in (10, 4):
    d = {m: np.array([r["acc"] for r in rows if r["classes"] == n_classes and r["method"] == m]) * 100
         for m in METHODS}
    e = {m: np.mean([r["eff_dim"] for r in rows if r["classes"] == n_classes and r["method"] == m]) for m in METHODS}
    diff = d["lda_greedy"] - d["random"]
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    for m in METHODS:
        print(f"{n_classes}クラス {m:10s} 平均 {d[m].mean():.2f}%  範囲 {d[m].min():.2f}〜{d[m].max():.2f}  実効次元 {e[m]:.1f}")
    print(f"{n_classes}クラス 差 lda_greedy − random: {diff.mean():+.2f}ポイント "
          f"[{diff.mean()-2.093*se:+.2f}, {diff.mean()+2.093*se:+.2f}]  上回った {int((diff>0).sum())}/{len(diff)}")
    for m in METHODS:
        ca = np.mean([r["class_acc"] for r in rows if r["classes"] == n_classes and r["method"] == m], axis=0)
        print(f"  {m:10s} クラス別: " + " ".join(f"{c}:{100*a:.1f}" for c, a in enumerate(ca)))
