"""クラス専用ピクセルの選択。

学習開始前にランダムに選ぶ方式（:func:`select_random_pixels`）を既定とする。

なぜランダム割り当てなのか
--------------------------
どの CCD 画素がどのクラスに強く反応するかは、散乱媒質の透過特性次第で
事前には分からない。しかし「事前に分からないから測ってから決める」設計は、
測定が学習途中の（まだ最適化されていない）位相に依存するという問題を生む。

そこで画素は無作為に割り当て、**どの画素をどう重み付けするかの判断は
MLP分類器の重み学習に委ねる**。これにより1ステップ目から学習可能な
分類器が存在し、意味のある損失・勾配が得られる。

強度統計にもとづく選択（:class:`IntensityRecorder`）も残してあるが、
上記の理由により実機では選択品質が安定しないため既定では使わない。
"""
import numpy as np
import torch

from . import config
from . import visualize


def select_random_pixels(seed=None):
    """CCD画素をランダムに、クラスごとに重複なく割り当てる。

    学習開始前に呼ぶことで、1ステップ目から学習可能な分類器を使える。

    Args:
        seed (int, optional): 乱数シード。``None`` なら実行ごとに異なる割り当てになる。
            再現性が必要な場合に指定する。

    Returns:
        tuple[list[torch.Tensor], int]: ``(class_pixels, n_total)``

        * ``class_pixels`` — クラスごとの画素インデックステンソルのリスト
        * ``n_total`` — 選択ピクセルの総数（分類器の入力次元）

    Note:
        ``replace=False`` で抽出するためクラス間で画素が重複しない。
        これは分類器が各クラスを独立な特徴で判別できるようにするための設計。
    """
    n_classes = config.NUM_CLASSES
    n_per_class = config.PIXELS_PER_CLASS
    n_total_pixels = config.CCD_SIZE * config.CCD_SIZE

    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_total_pixels, size=n_classes * n_per_class, replace=False)

    class_pixels = []
    for c in range(n_classes):
        block = chosen[c * n_per_class:(c + 1) * n_per_class]
        class_pixels.append(torch.tensor(np.sort(block), dtype=torch.long,
                                          device=config.DEVICE))
        print(f"[PIXEL] class{c}: {n_per_class}ピクセルをランダムに割り当て")

    return class_pixels, n_classes * n_per_class


class IntensityRecorder:
    """カメラ強度をクラス別に貯めるバッファ。

    現在の用途は選択ピクセルの配置図を描くことのみで、**学習には影響しない**。
    撮影済みの画像を貯めるだけなので追加のショットは発生しない。
    図を出した時点で蓄積を止め、メモリを解放する。

    Note:
        蓄積時に CPU へ退避する（``.detach().cpu()``）。
        Epoch 1 全体の強度を保持するため GPU に置くとメモリを圧迫するため。
        現在の設定では ``600枚 × 128 × 128 × 4 byte ≈ 39 MB``。
    """

    def __init__(self):
        self._images = {c: [] for c in range(config.NUM_CLASSES)}
        self._active = True

    def record(self, intensity, labels):
        """1バッチ分の強度をクラス別に追記する。

        Args:
            intensity (torch.Tensor): カメラ強度 ``(B, CCD_SIZE, CCD_SIZE)``。
                摂動前の :math:`I^0` を渡す。
            labels (torch.Tensor): 正解ラベル ``(B,)``。

        Note:
            :meth:`save_selection_figure` の呼び出し後は何もしない。
        """
        if not self._active:
            return
        for c in range(config.NUM_CLASSES):
            mask = labels == c
            if mask.any():
                self._images[c].append(intensity[mask].detach().cpu())

    def class_mean_maps(self):
        """クラスごとの平均強度画像を返す。

        .. math::

            M_c = \\frac{1}{N_c} \\sum_{b : y_b = c} I_b

        Returns:
            torch.Tensor: ``(NUM_CLASSES, CCD_SIZE, CCD_SIZE)``。
        """
        return torch.stack([
            torch.cat(self._images[c], dim=0).to(config.DEVICE).mean(dim=0)
            for c in range(config.NUM_CLASSES)
        ])

    def save_selection_figure(self, class_pixels):
        """選択ピクセルを実測の平均強度マップに重ねた図を保存する。

        保存後は蓄積を停止し、貯めた画像を破棄してメモリを解放する。
        2回目以降の呼び出しは何もしない。

        Args:
            class_pixels (list[torch.Tensor]): クラスごとの画素インデックス。

        Note:
            ``selected_pixels.png`` / ``.html`` を
            :data:`~modules_basic.config.RESULTS_DIR` に生成する。
        """
        if not self._active:
            return
        visualize.save_pixel_selection(class_pixels, self.class_mean_maps())
        # 以降は不要なので蓄積を停止してメモリを解放する
        self._active = False
        self._images = {c: [] for c in range(config.NUM_CLASSES)}

    def select_class_pixels(self):
        """クラスごとの平均強度画像から、専用ピクセルを重複なく選ぶ。

        .. deprecated::
           **現在は未使用**（:func:`select_random_pixels` を既定とする）。
           この方式は学習途中の強度統計を必要とするため、位相がまだ
           最適化されていない段階のデータに選択品質が左右される。

        手順:

        1. クラスごとに平均強度画像を作る
        2. ピーク強度が高いクラスから順に選択権を与える
        3. 各クラスは「まだどのクラスにも取られていない」明るいピクセルを
           :data:`~modules_basic.config.PIXELS_PER_CLASS` 個確保する

        Returns:
            tuple[list[torch.Tensor], int]: ``(class_pixels, n_total)``

        Note:
            手順2でピークが明るいクラスを優先するのは、明るいクラスと暗い
            クラスが同じ画素を欲しがった場合に、暗いクラスに先に取らせると
            明るいクラスの候補が枯れてしまうため。

            選択基準は「平均強度の大きさ」のみで、クラス間の **分離度** は
            考慮していない（先輩版にある Fisher 判別基準やスペックル空間相関を
            避ける分散選択は基本版には含めていない）。
        """
        mean_maps = []
        for c in range(config.NUM_CLASSES):
            images = torch.cat(self._images[c], dim=0).to(config.DEVICE)
            mean_maps.append(images.mean(dim=0))
            print(f"[PIXEL] class{c}: {images.shape[0]}枚の平均強度を計算")
        mean_maps = torch.stack(mean_maps)

        # ピークが明るいクラスから順に選ばせる（暗いクラスが先に取ると
        # 明るいクラスの候補が枯れやすいため）
        peak_order = mean_maps.reshape(config.NUM_CLASSES, -1).max(dim=1).values \
                              .argsort(descending=True).tolist()
        print(f"[PIXEL] 選択順（平均強度のピークが明るい順）: class {peak_order}")

        taken = set()
        class_pixels = [None] * config.NUM_CLASSES
        for c in peak_order:
            brightness_order = mean_maps[c].flatten().argsort(descending=True).tolist()
            chosen = []
            for pixel in brightness_order:
                if pixel not in taken:
                    chosen.append(pixel)
                    taken.add(pixel)
                if len(chosen) == config.PIXELS_PER_CLASS:
                    break
            class_pixels[c] = torch.tensor(chosen, dtype=torch.long, device=config.DEVICE)
            mean_val = mean_maps[c].flatten()[class_pixels[c]].mean()
            print(f"[PIXEL] class{c}: {len(chosen)}ピクセル確保（平均強度 {mean_val:.3f}）")

        visualize.save_pixel_selection(class_pixels, mean_maps)
        n_total = sum(len(p) for p in class_pixels)
        return class_pixels, n_total
