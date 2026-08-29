"""c-SPSA学習ループ。SLM位相パラメータをc-SPSAで、出力層(分類器)を通常のAdamで
交互に更新する。学習状態(W_phase・クラスター・class_pixels等)はTrainerが保持する。
"""
import gc
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from . import config
from .classifier import OutputLayer, extract_selected, region_mean_logits
from .clustering import ClusterSelector, create_clusters
from .datasets import sample_subset
from .optics import phase_constraint_ste
from .pixel_selection import IntensityAccumulator
from .spsa import get_spsa_params, make_cluster_perturbation


class Trainer:
    def __init__(self, optical, full_train, class_indices_train, classes_to_use_raw,
                 label_offset, uniform_regions):
        self.optical             = optical
        self.full_train          = full_train
        self.class_indices_train = class_indices_train
        self.classes_to_use_raw  = classes_to_use_raw
        self.label_offset        = label_offset
        self.uniform_regions     = uniform_regions

        self.criterion     = nn.CrossEntropyLoss()
        self.criterion_per = nn.CrossEntropyLoss(reduction='none')

        # ── SLMパラメータ・c-SPSA状態 ────────────────────────────
        self.W_phase          = torch.rand(1, config.SLM_SIZE, config.SLM_SIZE,
                                            device=config.device) * 2 * math.pi
        self.velocity         = torch.zeros_like(self.W_phase)
        self.update_history   = torch.zeros(config.SLM_SIZE, config.SLM_SIZE, device=config.device)
        self.gradient_history = torch.zeros(config.SLM_SIZE, config.SLM_SIZE, device=config.device)
        self.clusters         = create_clusters(config.SLM_SIZE, config.SLM_SIZE, config.num_clusters,
                                                 self.W_phase.squeeze(0),
                                                 self.gradient_history, self.update_history)
        self.cluster_selector = ClusterSelector(config.num_clusters)

        # ── 分類器状態 ────────────────────────────────────────────
        self.class_pixels  = None
        self.output_layer  = None
        self.output_optim  = None
        self.intensity_acc = IntensityAccumulator()

        # ── ログ ──────────────────────────────────────────────────
        self.loss_history = []
        self.acc_history  = []
        self.best_acc     = 0.0
        self.global_step  = 0
        self.tm_l0_count  = 0
        self.rebuild_log  = []

    def set_prebuilt_pixels(self, class_pixels, n_selected):
        """[改良D] image_mean / random モード用: 学習開始前にピクセルと出力層を確定する。"""
        self.class_pixels = class_pixels
        self._build_output_layer(n_selected)

    def _build_output_layer(self, n_selected):
        self.output_layer = OutputLayer(
            input_dim   = n_selected,
            hidden_dims = config.HIDDEN_DIMS,
            n_classes   = config.num_classes,
            dropout     = config.DROPOUT_RATE,
        ).to(config.device)
        self.output_optim = torch.optim.Adam(self.output_layer.parameters(), lr=config.OUTPUT_LR)
        return self.output_layer

    def run_epochs(self, start_epoch, total_epochs):
        prev_epoch_acc = 0.0

        for epoch in range(total_epochs):
            ep_label = start_epoch + epoch

            train_x, train_y = sample_subset(
                self.full_train, self.class_indices_train, self.classes_to_use_raw,
                self.label_offset, config.train_size_per_class, config.device, shuffle=True)
            train_loader = DataLoader(TensorDataset(train_x, train_y),
                                      batch_size=config.batch_size, shuffle=True)
            print(f"Epoch {ep_label}: 訓練データ再サンプリング ({len(train_y)}枚)")

            if self.class_pixels is None:
                print(f"  [分類器] Epoch1: 均等分割モード（仮分類・学習パラメータなし）")
            else:
                n_sel = sum(len(px) for px in self.class_pixels)
                print(f"  [分類器] [{config.PIXEL_SELECT_MODE}] 選択済みピクセル → "
                      f"DNN({n_sel}"
                      f"{''.join(f'->{h}(BN+ReLU+DO)' for h in config.HIDDEN_DIMS)}->{config.num_classes})  "
                      f"lr={config.OUTPUT_LR}  dropout={config.DROPOUT_RATE}")

            epoch_loss = 0.0; epoch_correct = 0; epoch_total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {ep_label}")
            for batch_idx, (images, labels) in enumerate(pbar):
                B = images.shape[0]
                current_acc = 100 * epoch_correct / max(epoch_total, 1)
                ak, ck = get_spsa_params(self.global_step, current_acc)

                cluster_idx    = self.cluster_selector.select(current_acc)
                active_cluster = self.clusters[cluster_idx]
                old_W          = self.W_phase.clone()

                # L0
                phi0 = (images + phase_constraint_ste(self.W_phase)).squeeze(1) \
                       if (images + self.W_phase).dim() == 4 \
                       else images + phase_constraint_ste(self.W_phase)
                I0 = self.optical.get_intensity(phi0); self.tm_l0_count += B; del phi0

                # class_mean / fisher モードのみEpoch1で強度を蓄積
                if config.PIXEL_SELECT_MODE in ('class_mean', 'fisher') and ep_label == 1:
                    self.intensity_acc.accumulate(I0, labels)

                with torch.no_grad():
                    if self.class_pixels is None:
                        logits0 = region_mean_logits(I0, self.uniform_regions)
                    else:
                        self.output_layer.eval()
                        logits0 = self.output_layer(extract_selected(I0, self.class_pixels))
                        self.output_layer.train()
                    L0_per = self.criterion_per(logits0, labels)
                current_loss = L0_per.mean().item()

                # L+
                d      = make_cluster_perturbation(self.W_phase.shape, active_cluster, config.device)
                W_plus = phase_constraint_ste(self.W_phase + ck * d)
                phi_p  = (images + W_plus).squeeze(1) \
                         if (images + W_plus).dim() == 4 \
                         else images + W_plus
                I_plus = self.optical.get_intensity(phi_p); del phi_p, W_plus
                with torch.no_grad():
                    if self.class_pixels is None:
                        Lp_per = self.criterion_per(region_mean_logits(I_plus, self.uniform_regions), labels)
                    else:
                        self.output_layer.eval()
                        Lp_per = self.criterion_per(
                            self.output_layer(extract_selected(I_plus, self.class_pixels)), labels)
                        self.output_layer.train()
                del I_plus

                # 勾配推定
                if config.USE_FORWARD_DIFF:
                    grad_est = ((Lp_per - L0_per).mean() / ck) * d
                else:
                    W_minus = phase_constraint_ste(self.W_phase - ck * d)
                    phi_m   = (images + W_minus).squeeze(1) \
                               if (images + W_minus).dim() == 4 \
                               else images + W_minus
                    I_minus = self.optical.get_intensity(phi_m); del phi_m, W_minus
                    with torch.no_grad():
                        if self.class_pixels is None:
                            Lm_per = self.criterion_per(
                                region_mean_logits(I_minus, self.uniform_regions), labels)
                        else:
                            self.output_layer.eval()
                            Lm_per = self.criterion_per(
                                self.output_layer(extract_selected(I_minus, self.class_pixels)), labels)
                            self.output_layer.train()
                    del I_minus
                    grad_est = ((Lp_per - Lm_per).mean() / (2 * ck)) * d
                del d, Lp_per

                # W_phase 更新
                if config.use_gradient_clipping:
                    grad_est = torch.clamp(grad_est, -config.gradient_clip_value, config.gradient_clip_value)
                self.velocity = config.momentum_coef * self.velocity - ak * grad_est
                self.W_phase  = self.W_phase + config.feedback_scale * self.velocity
                self.update_history   = 0.95*self.update_history + 0.05*torch.abs(self.W_phase - old_W).squeeze(0)
                self.gradient_history = 0.95*self.gradient_history + 0.05*grad_est.abs().squeeze(0)

                self.cluster_selector.update(cluster_idx, current_loss)

                # 出力層更新（class_pixelsが確定済みの場合）
                if self.class_pixels is not None:
                    self.output_optim.zero_grad()
                    feat0_grad = extract_selected(I0.detach(), self.class_pixels)
                    self.criterion(self.output_layer(feat0_grad), labels).backward()
                    self.output_optim.step()

                preds = logits0.detach().argmax(dim=1)
                epoch_correct += (preds == labels).sum().item()
                epoch_total   += B; epoch_loss += current_loss
                self.loss_history.append(current_loss)
                self.acc_history.append(100 * epoch_correct / epoch_total)

                pbar.set_postfix({
                    'Loss':    f'{epoch_loss/(batch_idx+1):.4f}',
                    'Acc':     f'{100*epoch_correct/epoch_total:.1f}%',
                    'Cluster': cluster_idx,
                    'ak':      f'{ak:.4f}',
                    'ck':      f'{ck:.4f}',
                    'TM':      self.optical.call_count,
                })
                del I0, logits0, L0_per, grad_est, old_W
                self.global_step += 1

            if torch.cuda.is_available(): torch.cuda.empty_cache()
            gc.collect()

            avg_loss   = epoch_loss / len(train_loader)
            acc        = 100 * epoch_correct / epoch_total
            acc_delta  = acc - prev_epoch_acc
            print(f"Epoch {ep_label}: Loss={avg_loss:.4f}, Acc={acc:.2f}%  "
                  f"(Δ={acc_delta:+.2f}%)  [TM累積: {self.optical.call_count}回]"
                  f"  [mode={config.PIXEL_SELECT_MODE}]")

            if acc > self.best_acc:
                self.best_acc = acc; torch.save(self.W_phase, 'W_phase_best.pth')
                print(f"  ★ベスト更新: {self.best_acc:.2f}%")

            # ── [改良B] クラスター動的再構築 ──────────────────────
            if ep_label >= config.CLUSTER_REBUILD_MIN_EPOCH and \
               acc_delta < config.CLUSTER_REBUILD_THRESHOLD:
                print(f"  [改良B] 精度改善 {acc_delta:+.2f}% < {config.CLUSTER_REBUILD_THRESHOLD}% "
                      f"→ クラスター再構築中...")
                self.clusters = create_clusters(
                    config.SLM_SIZE, config.SLM_SIZE, config.num_clusters,
                    self.W_phase.squeeze(0),
                    self.gradient_history,
                    self.update_history,
                )
                self.cluster_selector.reset()
                self.rebuild_log.append(ep_label)
                print(f"  [改良B] クラスター再構築完了  "
                      f"(累積再構築回数: {len(self.rebuild_log)})")

            prev_epoch_acc = acc

            # ── Epoch1終了後: class_mean / fisher モードのみピクセル選択 ──
            if ep_label == 1 and config.PIXEL_SELECT_MODE in ('class_mean', 'fisher') \
                    and config.NUM_PIXELS_PER_CLASS is not None:
                if config.PIXEL_SELECT_MODE == 'fisher':
                    print(f"\n  [PixelSelect/fisher+dispersed] Epoch1終了 → "
                          f"Fisher+空間分散(min_dist={config.FISHER_MIN_DIST})ピクセル選択中...")
                    self.class_pixels, n_selected = self.intensity_acc.select_by_fisher(
                        config.NUM_PIXELS_PER_CLASS,
                        min_dist=config.FISHER_MIN_DIST,
                    )
                else:
                    print(f"\n  [PixelSelect/class_mean] Epoch1終了 → "
                          f"クラス専用ピクセル選択中...")
                    self.class_pixels, n_selected = self.intensity_acc.select_by_class_mean(
                        config.NUM_PIXELS_PER_CLASS)

                self._build_output_layer(n_selected)
                n_params = sum(p.numel() for p in self.output_layer.parameters())
                print(f"  [PixelSelect/{config.PIXEL_SELECT_MODE}] DNN構造: {n_selected}"
                      f"{''.join(f'->{h}(BN+ReLU+DO)' for h in config.HIDDEN_DIMS)}->{config.num_classes}")
                print(f"  [PixelSelect/{config.PIXEL_SELECT_MODE}] 総パラメータ数: {n_params}  "
                      f"(MNISTの784次元に対して入力 {n_selected/784:.2f}倍)")
                print(f"  Epoch2以降: 選択済みピクセル → DNN(BN+Dropout) → CrossEntropy+Adam\n")

            if acc >= 95.0:
                print(f"目標達成 (Epoch {ep_label})")
                return True

        return False
