"""初期TPと学習済みTP（20エポック）の出力光強度分布がどれくらい似ているか（試行81〜85）。"""
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np, torch
from modules_basic import config
from modules_basic.datasets import load_mnist, split_search_data, subset_with_offset
from modules_basic.initial_tp_selection import InitialTpSelector, fisher_scores, initial_phase, selection_images
from modules_basic.mask_evaluators import JointTpEvaluator, JointTpSettings
from modules_basic.optics import OpticalSystem, quantize_phase
from modules_basic.pixel_optimization import capture_feature_pool
from modules_basic.trials import make_trials
settings = JointTpSettings.from_config()
train, test = load_mnist()
index_map, v_img, v_lab, t_img, t_lab = split_search_data(train, test, settings)
sel_images, sel_labels = selection_images(train, index_map, 300)
probe, probe_labels = subset_with_offset(train, index_map, 3600, 100)   # 比べるための画像 400枚
optical = OpticalSystem()
evaluator = JointTpEvaluator(optical, train, index_map, v_img, v_lab, t_img, t_lab,
                             tuple(config.CLASSIFIER_HIDDEN_DIMS), float(config.CLASSIFIER_DROPOUT), settings)
def per_image_corr(a, b):
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    return ((a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1))).numpy()
def rank_corr(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
rows = []
for trial in make_trials(range(81, 86)):
    w0 = initial_phase(trial.phase_seed)
    other = initial_phase(trial.phase_seed + 1000)
    selector = InitialTpSelector(optical, sel_images, sel_labels, trial, min_dist=10, mismatch_seed_offset=10000, batch_size=200)
    i0 = capture_feature_pool(optical, probe, w0, 200).double()
    io = capture_feature_pool(optical, probe, other, 200).double()
    F0 = fisher_scores(selector.features(trial.phase_seed), sel_labels).numpy()
    for method in ("random", "lda_greedy"):
        cols = selector.select(method, 52).columns.tolist()
        res = evaluator.evaluate_trial(cols, trial, keep_final_phase=True)
        w1 = res.final_phase.to(config.DEVICE)
        i1 = capture_feature_pool(optical, probe, w1, 200).double()
        F1 = fisher_scores(capture_feature_pool(optical, sel_images, w1, 200), sel_labels).numpy()
        q0, q1 = quantize_phase(w0), quantize_phase(w1)
        dphi = torch.remainder(q1 - q0 + math.pi, 2*math.pi) - math.pi
        rows.append({
            "trial": trial.index, "method": method, "val": res.validation_accuracy,
            "img_corr_init_final": float(np.mean(per_image_corr(i0, i1))),
            "img_corr_init_other": float(np.mean(per_image_corr(i0, io))),
            "selected_corr_init_final": float(np.mean(per_image_corr(i0[:, cols], i1[:, cols]))),
            "mean_map_corr": float(np.corrcoef(i0.mean(0), i1.mean(0))[0, 1]),
            "fisher_rank_corr": rank_corr(F0, F1),
            "phase_change_mean_abs_rad": float(dphi.abs().mean()),
            "phase_cos_similarity": float(torch.cos(dphi).mean()),
        })
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, ensure_ascii=False), flush=True)
json.dump(rows, open(out, "w"), indent=1)
