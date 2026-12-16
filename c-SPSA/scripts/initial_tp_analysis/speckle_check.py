"""スペックルの大きさを、隣の画素との相関係数（画像をまたいだもの・画像内のもの）で確かめる。"""
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "c-SPSA"))
import torch
from modules_basic import config
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.initial_tp_selection import initial_phase, selection_images, speckle_size
from modules_basic.mask_evaluators import JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.pixel_optimization import capture_feature_pool
train, test = load_mnist()
index_map, *_ = split_search_data(train, test, JointTpSettings.from_config())
images, labels = selection_images(train, index_map, 50)
optical = OpticalSystem()
f = capture_feature_pool(optical, images, initial_phase(config.TRIAL_PHASE_SEED_BASE + 40), 200)
x = f.reshape(-1, 128, 128).double()
print("speckle_size FWHM:", speckle_size(f))
# 画像内：平均を引いた強度の、ずらし量 k の相関
xi = x - x.mean(dim=(1, 2), keepdim=True)
for k in (1, 2, 3, 5, 10):
    a, b = xi[:, :, :-k], xi[:, :, k:]
    print(f"画像内 横に{k}px: r={((a*b).sum()/((a*a).sum()*(b*b).sum()).sqrt()).item():.3f}")
# 画像をまたいで：画素ごとの強度の揺れの、隣の画素との相関
xa = x - x.mean(dim=0, keepdim=True)
for k in (1, 2, 5, 10):
    a, b = xa[:, :, :-k], xa[:, :, k:]
    r = (a*b).sum(0) / ((a*a).sum(0)*(b*b).sum(0)).sqrt()
    print(f"画像間 横に{k}px: 相関の中央値 {r.median().item():.3f}")
