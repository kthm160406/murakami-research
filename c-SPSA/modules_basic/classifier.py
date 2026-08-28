"""カメラ強度画像からクラスを判定するための部品。

分類器は学習開始前に一度だけ用意し、全エポックで同じ方式を使う。

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - 段階
     - 方式
     - 学習パラメータ
   * - 学習開始前
     - MLP入力ピクセルをランダムに選択
     - —
   * - 全エポック
     - 選択ピクセル抽出 → MLP分類器
     - あり（Adam）

MLP分類器
---------
:class:`MLPClassifier` は先輩版の ``OutputLayer`` を基本版向けに整理したもの。
各隠れ層を ``Linear → BatchNorm1d → ReLU → Dropout`` の順に構成し、
最後にクラス数次元の線形層を置く。隠れ層とDropout率は
:data:`~modules_basic.config.CLASSIFIER_HIDDEN_DIMS` と
:data:`~modules_basic.config.CLASSIFIER_DROPOUT` で変更できる。

出力は softmax 前のロジットであり、損失には
:class:`torch.nn.CrossEntropyLoss` を使う。

均等分割方式を廃止した経緯
--------------------------
以前は Epoch 1 に限り、CCD を :data:`~modules_basic.config.NUM_CLASSES` 個の
矩形領域に均等分割し、各領域の平均強度をロジットとする学習パラメータなしの
仮分類器を使っていた。実機ではこれが破綻する。

**症状**\\ （実機ログ）

.. code-block:: text

    [TRAIN] Epoch 1 終了: loss=0.6940  acc=50.00%

* 精度がちょうど **50.00%**\\ （クラス均衡データで全画像を同一クラスと予測）
* 損失が **0.6940** :math:`\\approx \\ln 2 = 0.6931`\\ （2クラスのロジットがほぼ同値）

**原因**

``NUM_CLASSES=2``, ``CCD_SIZE=128`` では1領域が **8192画素** ある。
画像ごとの差はスペックルの細かい構造に現れるが、これだけの画素数を平均すると
その構造はならされて消える。残るのは各領域の総光量、すなわち光学系の幾何で
決まる **固定バイアス** である。結果としてロジットは画像によらず
``[5.00, 5.02]`` のようなほぼ一定値になり、argmax が常に同じクラスを返す。

**学習への影響**

ロジットがほぼ同値ということは :math:`L^+ \\approx L^0 \\approx \\ln 2` であり、
片側差分 :math:`(L^+ - L^0)/c_k` はノイズのみになる。つまり Epoch 1 の
c-SPSA 更新は **ノイズを最適化している**。さらに旧設計ではその位相の下で
撮った強度からピクセルを選ぶため、悪影響が Epoch 2 以降にも持ち越される。

.. note::
   シミュレーションでは同じ方式でも Epoch 1 に 66.5% が出ていた。
   ランダム TM は統計的に左右対称で固定バイアスが小さく、画像由来の微差が
   生き残るためである。**実機固有の問題** であり sim だけでは発見できない。

   画像情報そのものは強度に含まれている（旧設計でも Epoch 2 以降は 81.5% まで
   到達していた）。個別画素を見る分類器なら取り出せる情報を、領域平均が
   潰していた。
"""
import math

import numpy as np
import torch
import torch.nn as nn

from . import config


class LinearClassifier(nn.Module):
    """選択ピクセルの強度からクラスロジットを出す旧単層分類器。

    Args:
        input_dim (int): 入力次元。
            通常は ``MLP_INPUT_PIXELS`` を渡す。

    Note:
        現在の :class:`~modules_basic.trainer.Trainer` は
        :class:`MLPClassifier` を使用する。このクラスは線形ベースラインとの
        比較および後方互換のために残している。

        現在の設定（``input_dim=60``, ``NUM_CLASSES=2``）でのパラメータ数は
        ``60 × 2 + 2 = 122``。
    """

    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, config.NUM_CLASSES)

    def forward(self, x):
        """順伝播。

        Args:
            x (torch.Tensor): 選択ピクセルの強度 ``(B, input_dim)``。

        Returns:
            torch.Tensor: ロジット ``(B, NUM_CLASSES)``\\ 。softmax 適用前。
        """
        return self.linear(x)


class MLPClassifier(nn.Module):
    """選択ピクセルの強度を分類する多層パーセプトロン。

    先輩版 ``hashiguchi_modules.classifier.OutputLayer`` の構成を踏襲し、
    各隠れ層に ``Linear``、``BatchNorm1d``、``ReLU``、任意の
    ``Dropout`` を置く。最終層には活性化関数を付けず、クラスロジットを返す。

    Args:
        input_dim (int): 入力次元。通常は
            ``MLP_INPUT_PIXELS``。
        hidden_dims (tuple[int, ...] or list[int], optional): 隠れ層の次元。
            省略時は :data:`~modules_basic.config.CLASSIFIER_HIDDEN_DIMS`。
            空のタプルにすると単層線形分類器へ退化する。
        dropout (float, optional): Dropout率。省略時は
            :data:`~modules_basic.config.CLASSIFIER_DROPOUT`。

    Attributes:
        hidden_dims (tuple[int, ...]): 実際に使用する隠れ層構成。
        dropout (float): 実際に使用するDropout率。
        net (torch.nn.Sequential): MLP本体。

    Note:
        ``BatchNorm1d`` と ``Dropout`` を含むため、損失評価・推論時には
        ``eval()``、分類器更新時には ``train()`` へ切り替える必要がある。
        この切り替えは :class:`~modules_basic.trainer.Trainer` が行う。
    """

    def __init__(self, input_dim, hidden_dims=None, dropout=None):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = getattr(config, "CLASSIFIER_HIDDEN_DIMS", (32,))
        if dropout is None:
            dropout = getattr(config, "CLASSIFIER_DROPOUT", 0.0)

        self.hidden_dims = tuple(hidden_dims)
        self.dropout = float(dropout)

        if input_dim <= 0:
            raise ValueError(f"input_dim は正の整数である必要があります: {input_dim}")
        if any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError(f"隠れ層の次元はすべて正である必要があります: {self.hidden_dims}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout は 0 以上 1 未満である必要があります: {self.dropout}")

        layers = []
        in_dim = input_dim
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            ])
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, config.NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """順伝播してクラスロジットを返す。

        Args:
            x (torch.Tensor): 選択ピクセルの強度 ``(B, input_dim)``。

        Returns:
            torch.Tensor: softmax前のロジット ``(B, NUM_CLASSES)``。
        """
        return self.net(x)


def gather_pixels(intensity, class_pixels):
    """全クラスの選択ピクセルの強度を連結し、分類器への入力を作る。

    Args:
        intensity (torch.Tensor): カメラ強度 ``(B, CCD_SIZE, CCD_SIZE)``。
        class_pixels (list[torch.Tensor]): 内部保持用に分割された画素インデックス。
            全リストを連結して全クラスの判定へ共通に使用する。

    Returns:
        torch.Tensor: ``(B, MLP_INPUT_PIXELS)``。
        列の並びはクラス順に連結される（例: 列 0..29 がクラス0、
        列 30..59 がクラス1）。この並びは実行を通じて固定される。
    """
    flat = intensity.reshape(intensity.shape[0], -1)
    return flat[:, torch.cat(class_pixels)]


def split_ccd_into_regions():
    """CCDをクラス数分の矩形領域に均等分割し、各領域の画素インデックスを返す。

    .. deprecated::
       **この関数は学習経路から外れている。** モジュール冒頭の
       「均等分割方式を廃止した経緯」の理由により、均等分割＋領域平均による
       分類は実機で機能しないため使用しない。コードは残してあるが
       呼び出し元は無い。

    クラス数から格子の行数・列数を決める。

    .. math::

        n_{\\text{cols}} = \\lceil \\sqrt{C} \\rceil, \\qquad
        n_{\\text{rows}} = \\lceil C / n_{\\text{cols}} \\rceil

    Returns:
        list[torch.Tensor]: 長さ ``NUM_CLASSES``。各要素はその領域の
        flatten 画素インデックス。

    Note:
        領域数が ``n_rows × n_cols > NUM_CLASSES`` の場合、余った領域は
        作られず、その部分の CCD 画素はどのクラスにも割り当てられない
        （例: ``NUM_CLASSES=3`` では 4096 画素が未割当）。
    """
    size = config.CCD_SIZE
    n_classes = config.NUM_CLASSES

    n_cols = math.ceil(math.sqrt(n_classes))
    n_rows = math.ceil(n_classes / n_cols)
    row_step = size // n_rows
    col_step = size // n_cols

    regions = []
    for r in range(n_rows):
        for c in range(n_cols):
            if len(regions) >= n_classes:
                break
            row_end = (r + 1) * row_step if r < n_rows - 1 else size
            col_end = (c + 1) * col_step if c < n_cols - 1 else size
            rows, cols = np.meshgrid(
                np.arange(r * row_step, row_end),
                np.arange(c * col_step, col_end),
                indexing="ij",
            )
            flat_indices = (rows * size + cols).flatten()
            regions.append(torch.tensor(flat_indices, dtype=torch.long, device=config.DEVICE))
    return regions


def region_mean_logits(intensity, regions):
    """各領域の平均強度を並べてロジットとして返す。

    .. deprecated::
       :func:`split_ccd_into_regions` と対で使う関数のため、こちらも
       呼び出し元は無い。

    クラス :math:`c` のロジットは領域 :math:`R_c` の平均強度:

    .. math::

        \\text{logit}_{b,c} = \\frac{1}{|R_c|} \\sum_{p \\in R_c} I_{b,p}

    Args:
        intensity (torch.Tensor): カメラ強度 ``(B, CCD_SIZE, CCD_SIZE)``。
        regions (list[torch.Tensor]): :func:`split_ccd_into_regions` の戻り値。

    Returns:
        torch.Tensor: ``(B, NUM_CLASSES)``。

    Note:
        学習可能なパラメータを一切含まず、「クラス :math:`c` の光を領域
        :math:`R_c` に集めるように ``W`` を最適化せよ」という目標を
        損失関数として表現していることになる。

        実機で成立しないのは :math:`|R_c|` が数千画素あり、上式の平均が
        画像ごとの差をならしてしまうため。``regions`` を狭い領域に
        取り替えれば原理的には機能しうる。
    """
    flat = intensity.reshape(intensity.shape[0], -1)
    return torch.stack([flat[:, r].mean(dim=1) for r in regions], dim=1)
