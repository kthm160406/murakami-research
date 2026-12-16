"""学習前（0エポック）の検証精度：初期TP＋初期化したままのMLP（試行81〜90）。"""
import dataclasses, sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root / "c-SPSA"))
import numpy as np
from modules_basic import config
from modules_basic.datasets import load_mnist, split_search_data
from modules_basic.initial_tp_selection import InitialTpSelector, selection_images
from modules_basic.mask_evaluators import JointTpEvaluator, JointTpSettings
from modules_basic.optics import OpticalSystem
from modules_basic.trials import make_trials
settings = JointTpSettings.from_config()
from modules_basic.trainer import Trainer
Trainer.run = lambda self, *a, **k: None   # 学習しない
train, test = load_mnist()
index_map, v_img, v_lab, t_img, t_lab = split_search_data(train, test, settings)
sel_images, sel_labels = selection_images(train, index_map, 300)
optical = OpticalSystem()
ev = JointTpEvaluator(optical, train, index_map, v_img, v_lab, t_img, t_lab,
                      tuple(config.CLASSIFIER_HIDDEN_DIMS), float(config.CLASSIFIER_DROPOUT), settings)
acc = {"random": [], "lda_greedy": []}
for trial in make_trials(range(81, 91)):
    sel = InitialTpSelector(optical, sel_images, sel_labels, trial, min_dist=10, mismatch_seed_offset=10000, batch_size=200)
    for m in acc:
        r = ev.evaluate_trial(sel.select(m, 52).columns.tolist(), trial)
        acc[m].append(r.validation_accuracy)
        print(trial.index, m, round(100*r.validation_accuracy, 2), r.validation_class_accuracies, flush=True)
for m, a in acc.items():
    print(m, "平均", round(100*np.mean(a), 2), "範囲", round(100*min(a), 2), "-", round(100*max(a), 2))
