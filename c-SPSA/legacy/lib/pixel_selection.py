"""[改良D] ピクセル選択方式: class_mean / random / image_mean / fisher"""
import numpy as np
import torch
from torchvision import transforms

from . import config
from . import visualize as viz


def select_pixels_image_mean(n_pixels_per_class, classes_to_use_raw, label_offset,
                              class_indices_train, train_size_per_class, full_train):
    print(f"\n  [PixelSelect/image_mean] データセット画像平均からピクセル事前選択中...")

    resize_to_ccd = transforms.Resize(config.CCD_SIZE)
    mean_maps = []
    for c in classes_to_use_raw:
        idx_list = class_indices_train[c][:train_size_per_class]
        imgs = torch.stack([full_train[i][0] for i in idx_list])
        imgs_ccd = resize_to_ccd(imgs).squeeze(1)
        mean_maps.append(imgs_ccd.mean(dim=0).to(config.device))
        print(f"    class{c - label_offset}: {len(idx_list)}枚から画像平均計算")

    mean_maps = torch.stack(mean_maps)

    priority = mean_maps.reshape(config.num_classes, -1).max(dim=1).values
    order    = priority.argsort(descending=True).tolist()
    print(f"    選択優先順（明るい順）: class {order}")

    used   = set()
    pixels = [None] * config.num_classes
    for c in order:
        flat      = mean_maps[c].flatten()
        sorted_px = flat.argsort(descending=True).tolist()
        chosen    = []
        for px in sorted_px:
            if px not in used:
                chosen.append(px)
                used.add(px)
            if len(chosen) >= n_pixels_per_class:
                break
        pixels[c] = torch.tensor(chosen, dtype=torch.long, device=config.device)
        print(f"    class{c - label_offset}: {len(chosen)}ピクセル確保  "
              f"mean_intensity={flat[pixels[c]].mean():.4f}")

    viz.save_pixel_selection_result(pixels, mean_maps, n_pixels_per_class,
                                     title_suffix='image_mean')
    return pixels, sum(len(px) for px in pixels)


def select_pixels_random(n_pixels_per_class):
    print(f"\n  [PixelSelect/random] ランダムピクセル選択中...")
    total_pixels = config.CCD_SIZE * config.CCD_SIZE
    all_px       = list(np.random.permutation(total_pixels))
    order        = list(np.random.permutation(config.num_classes))
    print(f"    クラス選択順（ランダム）: {order}")

    pixels = [None] * config.num_classes
    ptr    = 0
    for c in order:
        chosen     = all_px[ptr: ptr + n_pixels_per_class]
        pixels[c]  = torch.tensor(chosen, dtype=torch.long, device=config.device)
        ptr       += n_pixels_per_class
        print(f"    class{c}: {len(chosen)}ピクセル選択  "
              f"pixel_range=[{min(chosen)}, {max(chosen)}]")

    dummy_maps = torch.zeros(config.num_classes, config.CCD_SIZE, config.CCD_SIZE, device=config.device)
    viz.save_pixel_selection_result(pixels, dummy_maps, n_pixels_per_class,
                                     title_suffix='random')
    return pixels, sum(len(px) for px in pixels)


class IntensityAccumulator:
    """
    Epoch1中の強度画像をクラス別に蓄積するバッファ。
    class_mean / fisher モードのピクセル選択に使う。
    """

    def __init__(self):
        self.I_by_class = {c: [] for c in range(config.num_classes)}

    def accumulate(self, I, labels):
        for c in range(config.num_classes):
            mask = (labels == c)
            if mask.sum() > 0:
                self.I_by_class[c].append(I[mask].detach().cpu())

    def select_by_class_mean(self, n_pixels_per_class):
        mean_maps = []
        for c in range(config.num_classes):
            imgs = torch.cat(self.I_by_class[c], dim=0).to(config.device)
            mean_maps.append(imgs.mean(dim=0))
            print(f"    class{c}: {imgs.shape[0]}サンプルから平均計算")

        mean_maps = torch.stack(mean_maps)

        priority = mean_maps.reshape(config.num_classes, -1).max(dim=1).values
        order    = priority.argsort(descending=True).tolist()
        print(f"    選択優先順（明るい順）: class {order}")

        used   = set()
        pixels = [None] * config.num_classes
        for c in order:
            flat      = mean_maps[c].flatten()
            sorted_px = flat.argsort(descending=True).tolist()
            chosen    = []
            for px in sorted_px:
                if px not in used:
                    chosen.append(px)
                    used.add(px)
                if len(chosen) >= n_pixels_per_class:
                    break
            pixels[c] = torch.tensor(chosen, dtype=torch.long, device=config.device)
            print(f"    class{c}: {len(chosen)}ピクセル確保  "
                  f"mean_intensity={flat[pixels[c]].mean():.4f}")

        viz.save_pixel_selection_result(pixels, mean_maps, n_pixels_per_class,
                                         title_suffix='class_mean')
        return pixels, sum(len(px) for px in pixels)

    def select_by_fisher(self, n_pixels_per_class, min_dist=None):
        """
        [改良D/fisher] + [案1/空間分散制約]

        Fisher score(p) = Σ_{i≠j}(μ_i(p) - μ_j(p))^2 / (Σ_i σ_i^2(p) + ε)

        [案1] スペックル空間相関を考慮した分散選択:
          スペックルサイズ ≈ min_dist [px] の相関領域内に
          すでに選択済みのピクセルがある場合はスキップする。
          これにより同一スペックル塊からの冗長な選択を防ぎ、
          空間的に独立した情報源からピクセルを分散させる。

          最大独立点数の目安: (CCD_SIZE / min_dist)^2
            CCD=128, min_dist=10 → 約163点
            4クラス×30px=120点 なので余裕あり

          補完が多発する場合: min_dist を下げるか NUM_PIXELS_PER_CLASS を減らすこと
        """
        if min_dist is None:
            min_dist = config.FISHER_MIN_DIST

        print(f"\n  [PixelSelect/fisher+dispersed] "
              f"Epoch1強度 → Fisher基準+空間分散(min_dist={min_dist})ピクセル選択中...")

        # ── 各クラスの強度テンソルを構築: (N_c, H, W) ──────────────
        class_tensors = []
        for c in range(config.num_classes):
            imgs = torch.cat(self.I_by_class[c], dim=0).to(config.device)   # (N_c, H, W)
            class_tensors.append(imgs)
            print(f"    class{c}: {imgs.shape[0]}サンプルから統計計算")

        # ── クラスごとの平均・分散: (num_classes, H*W) ──────────────
        P = config.CCD_SIZE * config.CCD_SIZE
        mu     = torch.stack([t.reshape(t.shape[0], -1).mean(dim=0)
                              for t in class_tensors])            # (C, P)
        sigma2 = torch.stack([t.reshape(t.shape[0], -1).var(dim=0, unbiased=False)
                              for t in class_tensors])            # (C, P)

        # ── Fisher score ────────────────────────────────────────────
        C         = config.num_classes
        inter_var = C * (mu ** 2).sum(dim=0) - mu.sum(dim=0) ** 2   # (P,)
        intra_var = sigma2.sum(dim=0)                                 # (P,)
        fisher_score = inter_var / (intra_var + 1e-8)                 # (P,)

        print(f"    Fisherスコア統計: "
              f"mean={fisher_score.mean():.4f}  "
              f"max={fisher_score.max():.4f}  "
              f"min={fisher_score.min():.4f}")

        # ── [案1] 空間分散制約付き貪欲割り当て ──────────────────────
        def too_close(px, coords, min_d):
            """
            px が coords リスト内のいずれかのピクセルと
            チェビシェフ距離 min_d 未満なら True を返す。
            チェビシェフ距離 = max(|Δrow|, |Δcol|) を使うことで
            正方形の排除領域を定義する（スペックル塊の形状に近い）。
            """
            if not coords:
                return False
            r, c = divmod(px, config.CCD_SIZE)
            for (er, ec) in coords:
                if abs(r - er) < min_d and abs(c - ec) < min_d:
                    return True
            return False

        sorted_px       = fisher_score.argsort(descending=True).tolist()
        used            = set()
        counts          = [0] * config.num_classes
        pixels          = [[] for _ in range(config.num_classes)]
        selected_coords = [[] for _ in range(config.num_classes)]   # (row, col) のリスト
        target          = n_pixels_per_class
        fallback_count  = [0] * config.num_classes   # 補完でカバーした数を記録

        for px in sorted_px:
            if px in used:
                continue

            # このピクセルで最も平均強度が高く、
            # 空間制約を満たし、まだ枠が残っているクラスを選ぶ
            best_c, best_mu = -1, -1.0
            for c in range(config.num_classes):
                if counts[c] >= target:
                    continue
                # [案1] 空間分散制約チェック
                if too_close(px, selected_coords[c], min_dist):
                    continue
                if mu[c, px].item() > best_mu:
                    best_mu, best_c = mu[c, px].item(), c

            if best_c == -1:
                continue

            r, c_coord = divmod(px, config.CCD_SIZE)
            pixels[best_c].append(px)
            selected_coords[best_c].append((r, c_coord))
            used.add(px)
            counts[best_c] += 1

            if all(cnt >= target for cnt in counts):
                break

        # ── 不足分の補完（空間制約なし）─────────────────────────────
        # 全ピクセルを未使用順にスキャンして補完
        # ※ 補完件数が多い場合は FISHER_MIN_DIST を下げることを検討
        remaining = [px for px in range(P) if px not in used]
        rem_ptr   = 0
        for c in range(config.num_classes):
            while counts[c] < target and rem_ptr < len(remaining):
                pixels[c].append(remaining[rem_ptr])
                rem_ptr        += 1
                counts[c]      += 1
                fallback_count[c] += 1

        # ── 結果ログ ────────────────────────────────────────────────
        px_tensors = [torch.tensor(px, dtype=torch.long, device=config.device)
                      for px in pixels]
        for c in range(config.num_classes):
            fb = fallback_count[c]
            fb_msg = f"  ★補完{fb}件" if fb > 0 else ""
            print(f"    class{c}: {counts[c]}ピクセル確保"
                  f"  fisher_score_mean={fisher_score[pixels[c]].mean():.4f}"
                  f"  mu_mean={mu[c, pixels[c]].mean():.4f}"
                  f"  min_dist={min_dist}{fb_msg}")

        total_fallback = sum(fallback_count)
        if total_fallback > 0:
            print(f"\n    [警告] 補完ピクセル合計: {total_fallback}件")
            print(f"    　→ FISHER_MIN_DIST を {min_dist} → {max(1, min_dist-2)} に下げるか")
            print(f"    　　 NUM_PIXELS_PER_CLASS を {n_pixels_per_class} → "
                  f"{n_pixels_per_class - (total_fallback // config.num_classes + 1)} に減らすことを検討")
        else:
            print(f"\n    補完なし: 全ピクセルを空間分散制約内で確保できました ✓")

        # ── 可視化・保存 ─────────────────────────────────────────────
        mean_maps = torch.stack([t.mean(dim=0) for t in class_tensors])  # (C,H,W)
        viz.save_pixel_selection_result(
            px_tensors, mean_maps, n_pixels_per_class,
            title_suffix='fisher_dispersed',
            score_map=fisher_score.reshape(config.CCD_SIZE, config.CCD_SIZE).cpu().numpy(),
            selected_coords=selected_coords,
            min_dist=min_dist,
        )
        return px_tensors, sum(len(px) for px in pixels)
