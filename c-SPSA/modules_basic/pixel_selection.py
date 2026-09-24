"""MLP入力ピクセルの選択。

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


def _class_pixel_counts(total):
    """合計ピクセル数を内部保持用のクラス別グループへ均等配分する。"""
    n_classes = config.NUM_CLASSES
    n_available = config.CCD_SIZE * config.CCD_SIZE
    if not n_classes <= total <= n_available:
        raise ValueError(
            f"MLP_INPUT_PIXELS は {n_classes}～{n_available} にしてください: {total}"
        )
    base, remainder = divmod(total, n_classes)
    return [base + (class_id < remainder) for class_id in range(n_classes)]


def select_random_pixels(seed=None):
    """MLPへ入力するCCD画素を重複なくランダムに選択する。

    チェックポイント形式との互換性のため内部ではクラス別リストに分けて
    保持するが、分類時には全リストを連結し、全クラスの判定へ共通に使用する。

    学習開始前に呼ぶことで、1ステップ目から学習可能な分類器を使える。

    Args:
        seed (int, optional): 乱数シード。``None`` なら実行ごとに異なる割り当てになる。
            再現性が必要な場合に指定する。

    Returns:
        tuple[list[torch.Tensor], int]: ``(class_pixels, n_total)``

        * ``class_pixels`` — 内部保持用に分割した画素インデックスのリスト
        * ``n_total`` — 選択ピクセルの総数（分類器の入力次元）

    Note:
        ``replace=False`` で抽出するためリスト間で画素が重複しない。
    """
    n_inputs = config.MLP_INPUT_PIXELS
    _class_pixel_counts(n_inputs)  # 入力数の範囲検査
    n_total_pixels = config.CCD_SIZE * config.CCD_SIZE

    fixed_indices = getattr(config, "MLP_PIXEL_INDICES", None)
    if fixed_indices is None:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(n_total_pixels, size=n_inputs, replace=False)
        selection_label = "ランダムに選択"
    else:
        chosen = np.asarray(fixed_indices, dtype=np.int64)
        n_fixed = chosen.size if chosen.ndim == 1 else 0
        if chosen.ndim != 1 or n_fixed != n_inputs:
            raise ValueError(
                "MLP_PIXEL_INDICESの要素数をMLP_INPUT_PIXELSと一致させてください: "
                f"indices={n_fixed}, inputs={n_inputs}"
            )
        if len(np.unique(chosen)) != len(chosen):
            raise ValueError("MLP_PIXEL_INDICESに重複したCCDピクセルがあります")
        if chosen.min() < 0 or chosen.max() >= n_total_pixels:
            raise ValueError(
                f"MLP_PIXEL_INDICESは0～{n_total_pixels - 1}の範囲にしてください"
            )
        selection_label = "固定座標を使用"

    class_pixels = split_into_class_groups(chosen)

    print(f"[PIXEL] CCD全{n_total_pixels}画素から{n_inputs}画素: {selection_label}")
    return class_pixels, n_inputs


def split_into_class_groups(chosen):
    """選択済みCCD画素をチェックポイント互換のクラス別グループへ分ける。

    グループ分けは保存形式の互換性のためだけに行うもので、分類時には
    :func:`~modules_basic.classifier.gather_pixels` が全グループを連結する。
    したがって分割の仕方は分類結果に影響しない。

    Args:
        chosen (array_like): flatten後のCCD画素インデックス列。

    Returns:
        list[torch.Tensor]: 長さ :data:`~modules_basic.config.NUM_CLASSES` の
        リスト。各要素は昇順に並んだ画素インデックス。

    Note:
        要素数がクラス数より少ない場合は空のグループができる。
        :func:`select_random_pixels` は事前に
        :func:`_class_pixel_counts` で範囲を検査するためこの状況にならないが、
        TPEが少数の入力数を試す探索経路ではありうる。
    """
    chosen = np.asarray(chosen, dtype=np.int64).reshape(-1)
    base, remainder = divmod(len(chosen), config.NUM_CLASSES)

    class_pixels = []
    offset = 0
    for class_id in range(config.NUM_CLASSES):
        count = base + (class_id < remainder)
        block = chosen[offset:offset + count]
        class_pixels.append(torch.tensor(np.sort(block), dtype=torch.long,
                                          device=config.DEVICE))
        offset += count
    return class_pixels


class IntensityRecorder:
    """旧方式の強度ベース選択用に、カメラ強度をクラス別に貯めるバッファ。

    現行のランダム選択を使う学習経路では生成されない。後方互換用の
    :meth:`select_class_pixels` を明示的に使う場合だけ必要になる。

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
            ``selected_pixels.png`` / ``.html`` を共通CCDマスクとして
            :data:`~modules_basic.config.RESULTS_DIR` に生成する。
        """
        if not self._active:
            return
        visualize.save_pixel_selection(class_pixels)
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
           :data:`~modules_basic.config.MLP_INPUT_PIXELS` をクラス間で均等配分した数だけ
           確保する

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
        class_counts = _class_pixel_counts(config.MLP_INPUT_PIXELS)
        for c in peak_order:
            brightness_order = mean_maps[c].flatten().argsort(descending=True).tolist()
            chosen = []
            for pixel in brightness_order:
                if pixel not in taken:
                    chosen.append(pixel)
                    taken.add(pixel)
                if len(chosen) == class_counts[c]:
                    break
            class_pixels[c] = torch.tensor(chosen, dtype=torch.long, device=config.DEVICE)
            mean_val = mean_maps[c].flatten()[class_pixels[c]].mean()
            print(f"[PIXEL] class{c}: {len(chosen)}ピクセル確保（平均強度 {mean_val:.3f}）")

        visualize.save_pixel_selection(class_pixels)
        n_total = sum(len(p) for p in class_pixels)
        return class_pixels, n_total
