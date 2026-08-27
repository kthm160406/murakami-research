r"""MNISTの読み込みとクラス別サンプリング。

MNIST 画像を光学系への入力（位相）に変換し、クラスごとに指定枚数を
取り出す部分を担う。

前処理パイプライン
------------------
1サンプルあたりの形状と値域の推移:

.. list-table::
   :header-rows: 1
   :widths: 8 24 24 16 28

   * - \\#
     - 変換
     - 出力形状
     - 値域
     - 説明
   * - 0
     - 元画像（PIL）
     - ``28 × 28``
     - ``[0, 255]``
     - MNIST原本
   * - 1
     - ``ToTensor()``
     - ``(1, 28, 28)``
     - ``[0, 1]``
     - float32化・255で除算
   * - 2
     - ``Pad(2)``
     - ``(1, 32, 32)``
     - ``[0, 1]``
     - 四辺に幅2のゼロ余白
   * - 3
     - ``Resize(SLM_SIZE)``
     - ``(1, 128, 128)``
     - ``[0, 1]``
     - バイリニア補間で拡大
   * - 4
     - ``Lambda(x * π)``
     - ``(1, 128, 128)``
     - ``[0, π]``
     - **位相への符号化**

``Pad(2)`` の意図
    28×28 を 32×32 にしてからリサイズする。32 は 128 の約数（128 = 32 × 4）で
    整数倍の拡大になるため、補間による縁のにじみが起きにくい。
    28 から直接 128 へ拡大すると 128/28 ≈ 4.571 の非整数倍となり輪郭が乱れる。

``× π`` の意図
    画素値 ``[0, 1]`` を位相 ``[0, π]`` に線形写像する。
    これが MNIST 画像を光学系への入力に変える中核処理である。

    .. list-table::
       :header-rows: 1
       :widths: 30 35 35

       * - 画素値
         - 位相
         - 複素振幅 :math:`e^{i\phi}`
       * - 0（背景）
         - 0
         - :math:`+1`
       * - 0.5
         - :math:`\pi/2`
         - :math:`+i`
       * - 1（筆跡）
         - :math:`\pi`
         - :math:`-1`

    値域を ``[0, π]`` に留めるのは、``[0, 2π)`` を使うと位相 0 と 2π が
    同一の複素振幅になり黒と白が光学的に区別できなくなるため。
    ``[0, π]`` なら :math:`e^{i0}=+1` と :math:`e^{i\pi}=-1` で
    最大の位相コントラストが得られる。

光学系での使われ方
------------------
この位相は :meth:`Trainer._capture <modules_basic.trainer.Trainer>` で
SLM 位相と **加算** される。物理的には「入力光に MNIST 画像の位相変調が
既にかかっており、その後 SLM で学習可能な位相 ``W`` を追加で与える」
という構成に相当する。合成位相の値域は概ね ``[0, 3π)``。
"""
import math

import numpy as np
import torch
from torchvision import datasets, transforms

from . import config


def load_mnist():
    """訓練・テストの MNIST データセットを返す。

    画像は :data:`~modules_basic.config.SLM_SIZE` にリサイズし、
    画素値 ``[0, 1]`` を位相 ``[0, π]`` に対応させる
    （詳細はモジュール冒頭の「前処理パイプライン」を参照）。

    Returns:
        tuple: ``(train_dataset, test_dataset)`` — torchvision の
        :class:`~torchvision.datasets.MNIST` オブジェクト。

    Note:
        :data:`~modules_basic.config.DATA_DIR` に MNIST を自動ダウンロード・
        展開する（初回のみ）。
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Pad(2),  # 28x28 → 32x32 にしてからリサイズすると縁が崩れない
        transforms.Resize(config.SLM_SIZE),
        transforms.Lambda(lambda x: x * math.pi),
    ])
    train = datasets.MNIST(str(config.DATA_DIR), train=True, transform=transform, download=True)
    test = datasets.MNIST(str(config.DATA_DIR), train=False, transform=transform, download=True)
    return train, test


def indices_by_class(dataset):
    """クラスラベルからサンプル番号リストへの辞書を作る。

    Args:
        dataset: torchvision データセット。

    Returns:
        dict[int, list[int]]: キーは ``0`` から
        ``NUM_CLASSES - 1`` のみ。それ以外のラベルは除外される。

    Warning:
        データセット全件を1回走査するが、各サンプルにアクセスするため
        ``transform`` が全件に対して実行される（28×28 → 128×128 の
        リサイズを6万回）。ラベルだけが必要なので本来は ``dataset.targets``
        を直接参照すれば高速化できるが、現在の実装は汎用性を優先している。
        既定設定では起動時に訓練6万件・テスト1万件の走査が発生し、
        これが起動時間の主要因となる。
    """
    classes = range(config.NUM_CLASSES)
    index_map = {c: [] for c in classes}
    for i, (_, label) in enumerate(dataset):
        if label in index_map:
            index_map[label].append(i)
    return index_map


def make_subset(dataset, index_map, n_per_class, shuffle=False):
    """各クラスから指定枚数を取り出してテンソル化する。

    Args:
        dataset: 元データセット。
        index_map (dict[int, list[int]]): :func:`indices_by_class` の戻り値。
        n_per_class (int): 各クラスから取り出す枚数。
        shuffle (bool): ``True`` なら候補をシャッフルしてから先頭
            ``n_per_class`` 件を取る。エポックごとの再サンプリング用。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(images, labels)``

        * ``images`` — ``(n_per_class × NUM_CLASSES, 1, SLM_SIZE, SLM_SIZE)``
        * ``labels`` — ``(n_per_class × NUM_CLASSES,)``

        いずれも :data:`~modules_basic.config.DEVICE` 上に置かれる。

    Note:
        サンプルはクラス順に連結される（``NUM_CLASSES=2``, ``n_per_class=300``
        なら 0..299 がクラス0、300..599 がクラス1）。この並びのままでは
        バッチにクラスの偏りが出るため、訓練側は ``DataLoader(shuffle=True)``
        で毎回並べ替える。

        訓練は毎エポック ``shuffle=True`` で引き直すため、
        ``TRAIN_SIZE_PER_CLASS=300`` でもエポックを重ねれば実質的に多様な
        サンプルを見ることになる（MNIST には各クラス約6000枚ある）。
        テストは ``shuffle=False`` で常に同じセットを使い、比較可能にする。

        全サンプルを一括して GPU に載せる点に注意。現在の設定では
        訓練約39 MB、テスト約13 MB。
    """
    selected = []
    for c in range(config.NUM_CLASSES):
        candidates = index_map[c]
        if shuffle:
            candidates = list(np.random.permutation(candidates))
        selected.extend(candidates[:n_per_class])

    images = torch.stack([dataset[i][0] for i in selected]).to(config.DEVICE)
    labels = torch.tensor([dataset[i][1] for i in selected], device=config.DEVICE)
    return images, labels
