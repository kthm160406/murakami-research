"""[改良A] SPSAパラメータのckコサインアニーリングと、クラスター摂動ベクトルの生成。"""
import math

import torch

from . import config


def get_spsa_params(k, acc=None):
    k1 = k + 1
    ak = config.SPSA_a0 / (config.SPSA_A + k1) ** config.SPSA_alpha

    cycle_pos    = k1 % config.CK_COSINE_CYCLE
    cosine_val   = (1 + math.cos(math.pi * cycle_pos / config.CK_COSINE_CYCLE)) / 2
    cosine_coef  = config.CK_COSINE_MIN + (config.CK_COSINE_MAX - config.CK_COSINE_MIN) * cosine_val
    ck           = max(config.SPSA_c0 * cosine_coef, config.CK_FLOOR)

    if acc is not None:
        if   acc >= 90: ak *= 0.3; ck = max(ck * 0.4, config.CK_FLOOR)
        elif acc >= 80: ak *= 0.5; ck = max(ck * 0.6, config.CK_FLOOR)
        elif acc >= 70: ak *= 0.7; ck = max(ck * 0.8, config.CK_FLOOR)

    return ak, ck


def make_cluster_perturbation(shape, active_cluster, device):
    d = torch.zeros(shape, device=device).flatten()
    for idx in active_cluster:
        d[idx] = 2*torch.randint(0,2,(1,),device=device).float().item()-1
    return d.reshape(shape)
