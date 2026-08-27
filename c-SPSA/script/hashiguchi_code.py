"""
c-SPSA + 片側差分 + クラス平均強度ピクセル選択 + 線形分類器 + MATLAB実機連携統合版
変更1: OUTPUT_LR = 1e-4（出力層過適合抑制）
変更3: train_size=200/class, epochs=8, 毎エポックSubset再サンプリング
変更4: エポック終了後に追加エポック数を対話的に指定可能
変更5: Epoch1終了後にクラス平均強度画像から各クラス専用ピクセルを選択（重複なし）
変更6: Epoch1: 均等分割の平均強度でargmax（仮分類）
       Epoch2以降: 選択済みピクセル → Linear(N_selected→num_classes) → CrossEntropy+Adam

[改良A] ckコサインアニーリング: 周期的にckを上げて局所解脱出
[改良B] クラスター動的再構築: 精度停滞時にcreate_clustersを再実行
[改良C] OutputLayerにDropout+BatchNorm追加: 過学習抑制

[改良D] ピクセル選択方式フラグ:
  PIXEL_SELECT_MODE = 'class_mean'  : Epoch1強度平均（元の方式）
  PIXEL_SELECT_MODE = 'random'      : ランダム選択（排他性保証）
  PIXEL_SELECT_MODE = 'image_mean'  : 学習前にMNIST画像平均から決定（事前固定）
  PIXEL_SELECT_MODE = 'fisher'      : Epoch1強度からFisher基準で識別力の高いピクセルを選択
                                      score(p) = Σ_{i≠j}(μ_i(p)-μ_j(p))^2 / (Σ_i σ_i^2(p) + ε)
                                      クラス間分散大・クラス内分散小のピクセルを優先選択
                                      [案1追加] 空間分散制約: スペックル相関領域を避けて
                                      独立した情報源から分散選択（min_dist パラメータで制御）

TASK 選択:
  'mnist'         : 手書き数字 (0-9)                   難易度: 易
  'fashion_mnist' : 衣類・ファッション (10クラス)       難易度: 中
  'kmnist'        : 崩し字ひらがな (10クラス)           難易度: 中難
  'emnist'        : 手書きアルファベット (26クラス)      難易度: 中
  'cifar10_gray'  : 自然画像グレースケール変換 (10クラス) 難易度: 難

------------------------------------------------------------------
[モジュール化] ハイパーパラメータ・光学系・クラスタリング・ピクセル選択・
学習ループ・可視化は script/ と同階層の hashiguchi_modules/ 以下に分割されている。
このファイルは実験全体の流れ（データ準備 → 学習 → 推論 → 結果保存）を
組み立てるオーケストレーション用スクリプト。
------------------------------------------------------------------
"""
import gc
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.metrics import classification_report

from hashiguchi_modules import config
from hashiguchi_modules import visualize as viz
from hashiguchi_modules.classifier import extract_selected, make_uniform_regions, region_mean_logits
from hashiguchi_modules.datasets import build_class_indices, get_label_offset, load_datasets, sample_subset
from hashiguchi_modules.optics import OpticalSystem, phase_constraint_ste
from hashiguchi_modules.pixel_selection import select_pixels_image_mean, select_pixels_random
from hashiguchi_modules.trainer import Trainer

print("Using device:", config.device)
config.print_summary()

# ============================================================
# データ準備（毎エポック再サンプリング対応）
# ============================================================
print(f"データ準備中... [TASK={config.TASK}]")

label_offset        = get_label_offset(config.TASK)
classes_to_use_raw  = [c + label_offset for c in range(config.num_classes)]

full_train, full_test = load_datasets(config.TASK, config.SLM_SIZE)

class_indices_train = build_class_indices(full_train, classes_to_use_raw)
class_indices_test  = build_class_indices(full_test, classes_to_use_raw)

test_x, test_y = sample_subset(full_test, class_indices_test, classes_to_use_raw,
                               label_offset, config.test_size_per_class, config.device)
print(f"テスト: {len(test_y)}枚")

# ============================================================
# 光学系
# ============================================================
optical = OpticalSystem(config.SLM_SIZE, config.CCD_SIZE, config.TM_PATH, config.device,
                        use_matlab=config.USE_MATLAB)

# ============================================================
# 分類器の均等分割領域（Epoch1の仮分類に使用）
# ============================================================
uniform_regions = make_uniform_regions(config.CCD_SIZE, config.num_classes, config.device)
print(f"均等分割領域サイズ: {[len(r) for r in uniform_regions]}")

# ============================================================
# 学習準備（SLMパラメータ・c-SPSA状態の初期化）
# ============================================================
trainer = Trainer(optical, full_train, class_indices_train, classes_to_use_raw,
                  label_offset, uniform_regions)

# ============================================================
# [改良D] image_mean / random モードの場合は学習開始前にピクセルを確定
# ============================================================
if config.PIXEL_SELECT_MODE == 'image_mean':
    print(f"\n[改良D] image_mean モード: 学習開始前にピクセル選択を実行")
    class_pixels, n_selected_pre = select_pixels_image_mean(
        config.NUM_PIXELS_PER_CLASS, classes_to_use_raw, label_offset,
        class_indices_train, config.train_size_per_class, full_train)
    trainer.set_prebuilt_pixels(class_pixels, n_selected_pre)
    n_params_pre = sum(p.numel() for p in trainer.output_layer.parameters())
    print(f"  DNN構造: {n_selected_pre}"
          f"{''.join(f'->{h}(BN+ReLU+DO)' for h in config.HIDDEN_DIMS)}->{config.num_classes}")
    print(f"  総パラメータ数: {n_params_pre}")
    print(f"  全エポックで選択済みピクセル → DNN(BN+Dropout) → CrossEntropy+Adam\n")

elif config.PIXEL_SELECT_MODE == 'random':
    print(f"\n[改良D] random モード: 学習開始前にランダムピクセル選択を実行")
    class_pixels, n_selected_pre = select_pixels_random(config.NUM_PIXELS_PER_CLASS)
    trainer.set_prebuilt_pixels(class_pixels, n_selected_pre)
    n_params_pre = sum(p.numel() for p in trainer.output_layer.parameters())
    print(f"  DNN構造: {n_selected_pre}"
          f"{''.join(f'->{h}(BN+ReLU+DO)' for h in config.HIDDEN_DIMS)}->{config.num_classes}")
    print(f"  総パラメータ数: {n_params_pre}")
    print(f"  全エポックで選択済みピクセル → DNN(BN+Dropout) → CrossEntropy+Adam\n")

# class_mean / fisher の場合は従来どおりEpoch1終了後に選択するため、ここでは何もしない

# ============================================================
# 初回学習
# ============================================================
print(f"\n{'='*60}")
print(f"mode={config.training_mode}  diff={'片側' if config.USE_FORWARD_DIFF else '中心差分'}")
print(f"train={config.train_size_per_class}/class  epochs={config.epochs}")
print(f"pixels_per_class={config.NUM_PIXELS_PER_CLASS}  hidden_dims={config.HIDDEN_DIMS}  "
      f"output_lr={config.OUTPUT_LR}  dropout={config.DROPOUT_RATE}")
print(f"[改良D] PIXEL_SELECT_MODE = '{config.PIXEL_SELECT_MODE}'")
print(f"[案1]   FISHER_MIN_DIST   = {config.FISHER_MIN_DIST}px  "
      f"(推定最大独立点: {int((config.CCD_SIZE/config.FISHER_MIN_DIST)**2)}点  "
      f"必要数: {config.num_classes*config.NUM_PIXELS_PER_CLASS}点)")
if config.PIXEL_SELECT_MODE in ('class_mean', 'fisher'):
    n_in     = config.num_classes * config.NUM_PIXELS_PER_CLASS
    n_params = config.count_params(n_in, config.HIDDEN_DIMS, config.num_classes)
    arch_str = (f"{n_in}"
                + "".join(f"->{h}(BN+ReLU+DO)" for h in config.HIDDEN_DIMS)
                + f"->{config.num_classes}")
    print(f"Epoch1: 均等分割argmax  →  Epoch2以降: [{arch_str}] params={n_params}")
else:
    print(f"全エポック: 事前選択ピクセル → DNN → CrossEntropy+Adam")
print(f"MNISTベースライン(784dim)に対して入力次元比: "
      f"{config.num_classes*config.NUM_PIXELS_PER_CLASS/784:.2f}倍")
print(f"[改良A] ckコサイン: cycle={config.CK_COSINE_CYCLE} min={config.CK_COSINE_MIN} floor={config.CK_FLOOR}")
print(f"[改良B] クラスター再構築: Δacc < {config.CLUSTER_REBUILD_THRESHOLD}% で発動")
print(f"[改良C] Dropout={config.DROPOUT_RATE} + BatchNorm")
print(f"{'='*60}\n")

early_stop        = trainer.run_epochs(start_epoch=1, total_epochs=config.epochs)
completed_epochs  = config.epochs

train_tm_calls = optical.call_count
print(f"\n学習完了  最高精度: {trainer.best_acc:.2f}%")
if trainer.rebuild_log:
    print(f"クラスター再構築エポック: {trainer.rebuild_log}")
torch.save(trainer.W_phase, 'W_phase_final.pth')

# ============================================================
# 追加エポック対話ループ
# ============================================================
if not early_stop:
    while True:
        print(f"\n{'─'*60}")
        print(f"  現在 {completed_epochs} エポック完了  /  最高精度: {trainer.best_acc:.2f}%")
        print(f"  追加エポック数を入力してください。")
        print(f"  　0 または Enter のみ → このまま終了して評価へ進む")
        print(f"{'─'*60}")
        try:
            raw = input("  追加エポック数 > ").strip()
        except EOFError:
            raw = "0"

        if raw == "" or raw == "0":
            print("  追加なし。評価へ進みます。")
            break

        try:
            extra = int(raw)
        except ValueError:
            print(f"  ※ 整数を入力してください（入力値: '{raw}'）")
            continue

        if extra < 0:
            print("  ※ 正の整数を入力してください。")
            continue

        print(f"\n  追加 {extra} エポック開始"
              f"（Epoch {completed_epochs+1} ～ {completed_epochs+extra}）\n")
        early_stop = trainer.run_epochs(start_epoch=completed_epochs+1, total_epochs=extra)
        completed_epochs += extra
        torch.save(trainer.W_phase, 'W_phase_final.pth')
        print(f"\n  追加学習完了  最高精度: {trainer.best_acc:.2f}%")
        if trainer.rebuild_log:
            print(f"  クラスター再構築エポック: {trainer.rebuild_log}")
        train_tm_calls = optical.call_count

        if early_stop:
            print("  目標精度に達したため追加エポックを終了します。")
            break

# ============================================================
# 推論（全テストデータを一括送信）
# ============================================================
print(f"推論中... ({len(test_y)}枚 一括送信)")
with torch.no_grad():
    W_phase = trainer.W_phase
    phi = (test_x + phase_constraint_ste(W_phase)).squeeze(1) \
          if (test_x + phase_constraint_ste(W_phase)).dim() == 4 \
          else test_x + phase_constraint_ste(W_phase)
    I_all = optical.get_intensity(phi)
    if trainer.class_pixels is not None:
        feat_all = extract_selected(I_all, trainer.class_pixels)
        trainer.output_layer.eval()
        all_preds = trainer.output_layer(feat_all).argmax(dim=1).cpu().numpy()
    else:
        all_preds = region_mean_logits(I_all, uniform_regions).argmax(dim=1).cpu().numpy()

all_labels = test_y.cpu().numpy()
all_preds  = np.array(all_preds)
accuracy   = 100 * (all_preds == all_labels).sum() / len(all_labels)
infer_tm   = optical.call_count - train_tm_calls

# ============================================================
# 結果表示
# ============================================================
class_names = [config.TASK_CLASS_NAMES[config.TASK][c] for c in range(config.num_classes)]

final_params = sum(p.numel() for p in trainer.output_layer.parameters()) if trainer.output_layer else 0
final_n_in   = config.num_classes * config.NUM_PIXELS_PER_CLASS
print(f"\n{'='*60}")
print(f"  TASK: {config.TASK}")
print(f"  [改良D] PIXEL_SELECT_MODE: {config.PIXEL_SELECT_MODE}")
print(f"  [案1]   FISHER_MIN_DIST:   {config.FISHER_MIN_DIST}px")
print(f"  テスト精度: {accuracy:.2f}%  (学習ベスト: {trainer.best_acc:.2f}%)")
print(f"  乖離: {trainer.best_acc - accuracy:.2f}%")
print(f"  総エポック数: {completed_epochs}")
print(f"  DNN構造: {final_n_in}"
      + "".join(f"->{h}(BN+ReLU+DO)" for h in config.HIDDEN_DIMS)
      + f"->{config.num_classes}  パラメータ数={final_params}")
print(f"  MNISTの784次元に対して入力次元比: {final_n_in/784:.2f}倍")
print(f"  TM計算（学習/推論/合計）: {train_tm_calls}/{infer_tm}/{optical.call_count}回")
print(f"  [改良B] クラスター再構築エポック: {trainer.rebuild_log if trainer.rebuild_log else 'なし'}")
print(f"{'='*60}")
print("\n--- クラスごと精度 ---")
for i, c in enumerate(config.classes_to_use):
    mask = (all_labels == c)
    print(f"  {class_names[i]:12s}: {100*(all_preds[mask]==c).sum()/mask.sum():.2f}%"
          f"  ({mask.sum()} samples)")
print("\n--- Classification Report ---")
print(classification_report(all_labels, all_preds, target_names=class_names))

# ============================================================
# 可視化
# ============================================================
viz.plot_intensity_distributions(test_x, test_y, optical, trainer.W_phase, trainer.class_pixels,
                                 config.classes_to_use, class_names, accuracy)
viz.plot_confusion_matrix(all_labels, all_preds, config.TASK, config.classes_to_use,
                          class_names, accuracy)
viz.plot_training_curves(trainer.loss_history, trainer.acc_history, completed_epochs,
                         trainer.rebuild_log)

# ============================================================
# 後処理
# ============================================================
optical.cleanup()
del trainer
if torch.cuda.is_available(): torch.cuda.empty_cache()
gc.collect()
print(f"\n完了  [PIXEL_SELECT_MODE={config.PIXEL_SELECT_MODE}+dispersed  "
      f"FISHER_MIN_DIST={config.FISHER_MIN_DIST}]")
