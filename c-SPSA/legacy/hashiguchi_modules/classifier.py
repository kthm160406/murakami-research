"""分類ヘッド(OutputLayer)と、均等分割 / 選択済みピクセルによるロジット計算。"""
import math

import numpy as np
import torch
import torch.nn as nn


class OutputLayer(nn.Module):
    """
    [改良C] BatchNorm + Dropout を各隠れ層に追加
    DROPOUT_RATE=0.0 にすれば旧挙動と同じ
    """
    def __init__(self, input_dim, hidden_dims, n_classes, dropout=0.3):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))   # [改良C] BatchNorm
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))  # [改良C] Dropout
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def make_uniform_regions(ccd_size, n_classes, device):
    H = W = ccd_size
    regions = []
    n_cols  = math.ceil(math.sqrt(n_classes))
    n_rows  = math.ceil(n_classes / n_cols)
    h_step  = H // n_rows
    w_step  = W // n_cols
    for r in range(n_rows):
        for c in range(n_cols):
            if len(regions) >= n_classes:
                break
            h_start, h_end = r*h_step, (r+1)*h_step if r < n_rows-1 else H
            w_start, w_end = c*w_step, (c+1)*w_step if c < n_cols-1 else W
            ii, jj = np.meshgrid(np.arange(h_start, h_end),
                                  np.arange(w_start, w_end), indexing='ij')
            idx = (ii * W + jj).flatten()
            regions.append(torch.tensor(idx, dtype=torch.long, device=device))
    return regions


def region_mean_logits(I, pixels):
    I_flat = I.reshape(I.shape[0], -1)
    return torch.stack(
        [I_flat[:, px].mean(dim=1) for px in pixels], dim=1
    )


def extract_selected(I, all_pixels):
    I_flat   = I.reshape(I.shape[0], -1)
    combined = torch.cat(all_pixels)
    return I_flat[:, combined]
