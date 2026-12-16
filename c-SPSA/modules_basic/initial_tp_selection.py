r"""初期TPの強度で、MLPへ入力するCCD画素を学習前に選ぶ。

学習を始める前に、その試行の初期TPで訓練画像を撮り、クラスを見分けやすい
CCD画素の上位 N 個をMLPの入力にする。BO（段階2）のように候補ごとに学習し直す
必要がなく、撮影は選ぶための1回（既定で1,200枚）だけで済む。
計画は ``c-SPSA/plans/initial_tp_pixel_selection.md`` にある。

点数（Fisher 比）
-----------------
画素 :math:`p` について、クラス :math:`c` の強度の平均を :math:`\mu_c(p)`、
分散（母分散）を :math:`\sigma_c^2(p)` として

.. math::

   F(p) = \frac{\sum_{i<j} (\mu_i(p) - \mu_j(p))^2}{\sum_c \sigma_c^2(p) + 10^{-8}}

とする（先輩版 ``select_by_fisher`` と同じ式）。平均の差だけで選ぶと、明るい画素
ほど差も大きく出て「明るさで選ぶ」のと同じになるため、クラス内の分散で割る。
クラスの組ごとの点数
:math:`F_{ij}(p) = (\mu_i - \mu_j)^2 / (\sigma_i^2 + \sigma_j^2 + 10^{-8})`
も :func:`pairwise_fisher_scores` で求める。

比べる方式
----------
============================ ================================================
方式名                       選び方
============================ ================================================
``random``                   :func:`~modules_basic.pixel_optimization.subset_columns`
                             （段階1と同じ座標）
``fisher_top``               :math:`F(p)` の上位 N 個（間隔の制約なし）
``fisher_dist``              :math:`F(p)` の高い順に、選んだ画素との
                             チェビシェフ距離が ``min_dist`` 未満なら飛ばす
``fisher_pair``              クラスの組を順に回り、その組の :math:`F_{ij}` の
                             高い画素を1つずつ取る（間隔の制約あり）
``fisher_mismatch``          ``fisher_dist`` と同じ選び方を、**別の初期TP**
                             （シード + ``mismatch_seed_offset``）の強度で行う
``optimized``                呼び出し側が渡した座標（段階2の採用マスク）
============================ ================================================

どの方式も高い順に貪欲に取るので、少ない N の選択は多い N の選択の先頭と
一致する（段階1のランダム座標と同じ入れ子の性質）。間隔の制約で N 個
そろわないときは、制約を黙ってゆるめずに :class:`ValueError` で止める。

乱数
----
このモジュールは乱数を消費しない。初期TPは専用の ``torch.Generator`` で作り、
画像は各クラスの先頭から決まった枚数を取り、simの撮影は決定的である。
そのため、選択を挟んでも学習の乱数（``seed_everything``）には影響しない。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch

from . import config
from .datasets import subset_with_offset
from .pixel_optimization import capture_feature_pool, subset_columns

#: Fisher 比の分母に足す小さな値（先輩版と同じ）。
EPSILON = 1e-8

#: :func:`select_columns` が受け付ける方式名。
METHODS = ("random", "fisher_top", "fisher_dist", "fisher_pair",
           "fisher_mismatch", "optimized")

#: 初期TPの強度で選ぶ方式（撮影が必要な方式）。
FISHER_METHODS = ("fisher_top", "fisher_dist", "fisher_pair", "fisher_mismatch")


def initial_phase(seed):
    """:class:`~modules_basic.trainer.Trainer` と同じ式で初期TPを作る。

    同じシードでもCPUとGPUでは乱数列が違うため、常にCPUの専用
    ``torch.Generator`` で ``[0, 2π)`` の一様乱数を作ってから
    :data:`~modules_basic.config.DEVICE` へ移す。専用の Generator を使うので、
    PyTorch全体の乱数状態は変わらない。

    Args:
        seed (int or None): 初期TPのシード。``None`` なら実行ごとに異なる初期TP。

    Returns:
        torch.Tensor: ``(SLM_SIZE, SLM_SIZE)`` の位相。
    """
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
    return (
        torch.rand(config.SLM_SIZE, config.SLM_SIZE, generator=generator)
        * 2 * math.pi
    ).to(config.DEVICE)


def selection_images(train_dataset, search_index_map, n_per_class):
    """選ぶのに使う画像（学習の母集団の各クラス先頭 ``n_per_class`` 枚）を返す。

    検証画像とテスト画像は使わない。判断に使う画像で選ぶと、精度を高く
    見積もるため。乱数を使わないので、学習の乱数に影響しない。

    Args:
        train_dataset: MNIST訓練セット。
        search_index_map (dict[int, list[int]]): 学習の母集団
            （:func:`~modules_basic.datasets.split_search_data` の戻り値）。
        n_per_class (int): 1クラスあたりの枚数。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: CPU上の画像
        ``(n_per_class × NUM_CLASSES, 1, SLM_SIZE, SLM_SIZE)`` とラベル。
    """
    if n_per_class < 2:
        raise ValueError(f"分散を求めるため、1クラス2枚以上にしてください: {n_per_class}")
    return subset_with_offset(train_dataset, search_index_map, 0, n_per_class)


def _class_statistics(features, labels):
    """クラスごとの平均と母分散 ``(NUM_CLASSES, 画素数)`` を float64 で返す。"""
    values = torch.as_tensor(features).detach().to("cpu", torch.float64)
    labels = torch.as_tensor(labels).detach().cpu()
    means, variances = [], []
    for class_id in range(config.NUM_CLASSES):
        rows = values[labels == class_id]
        if len(rows) < 2:
            raise ValueError(
                f"クラス{class_id}の画像が{len(rows)}枚しかありません（2枚以上必要）")
        means.append(rows.mean(dim=0))
        variances.append(rows.var(dim=0, unbiased=False))
    return torch.stack(means), torch.stack(variances)


def fisher_scores(features, labels):
    """全画素の Fisher 比 :math:`F(p)` を求める。

    Args:
        features (torch.Tensor): ``(画像数, CCD_SIZE**2)`` の強度。
        labels (torch.Tensor): ``(画像数,)`` のラベル。

    Returns:
        torch.Tensor: CPU上の ``(CCD_SIZE**2,)``、dtype ``float64``。
    """
    means, variances = _class_statistics(features, labels)
    between = torch.zeros(means.shape[1], dtype=torch.float64)
    for i, j in combinations(range(len(means)), 2):
        between += (means[i] - means[j]) ** 2
    return between / (variances.sum(dim=0) + EPSILON)


def class_pairs():
    """クラスの組 ``(i, j)``（``i < j``）を決まった順に返す。"""
    return list(combinations(range(config.NUM_CLASSES), 2))


def pairwise_fisher_scores(features, labels):
    """クラスの組ごとの点数 :math:`F_{ij}(p)` を求める。

    Returns:
        torch.Tensor: CPU上の ``(組の数, CCD_SIZE**2)``、dtype ``float64``。
        組の並びは :func:`class_pairs` と同じ。
    """
    means, variances = _class_statistics(features, labels)
    return torch.stack([
        (means[i] - means[j]) ** 2 / (variances[i] + variances[j] + EPSILON)
        for i, j in class_pairs()
    ])


def _descending_order(scores):
    """点数の高い順の画素番号。同点は画素番号の小さい方を先にする。"""
    values = np.asarray(torch.as_tensor(scores).detach().cpu(), dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError("点数に NaN があります")
    return np.lexsort((np.arange(values.size), -values))


class _Spacing:
    """選んだ画素の周りに、チェビシェフ距離 ``min_dist`` 未満の禁止域を作る。"""

    def __init__(self, min_dist):
        if min_dist < 0:
            raise ValueError(f"min_dist は0以上にしてください: {min_dist}")
        self.size = config.CCD_SIZE
        self.radius = int(min_dist) - 1
        self.blocked = np.zeros((self.size, self.size), dtype=bool)

    def allowed(self, pixel):
        row, col = divmod(int(pixel), self.size)
        return not self.blocked[row, col]

    def take(self, pixel):
        row, col = divmod(int(pixel), self.size)
        if self.radius >= 0:
            self.blocked[max(row - self.radius, 0):row + self.radius + 1,
                         max(col - self.radius, 0):col + self.radius + 1] = True
        else:
            self.blocked[row, col] = True


def _shortage(n, found, min_dist):
    return ValueError(
        f"間隔 {min_dist}px の制約で {n} 個そろいません（{found} 個で打ち止め）。"
        "min_dist を下げるか、画素数を減らしてください")


def select_dispersed(scores, n, min_dist):
    """点数の高い順に、チェビシェフ距離 ``min_dist`` 以上離れた画素を ``n`` 個選ぶ。

    ``min_dist`` が0か1なら、単純な上位 ``n`` 個になる。

    Args:
        scores (torch.Tensor): ``(CCD_SIZE**2,)`` の点数。
        n (int): 選ぶ画素数。
        min_dist (int): 画素どうしの最小のチェビシェフ距離 [px]。

    Returns:
        torch.Tensor: 選んだ順（点数の高い順）の画素番号 ``(n,)``、dtype ``int64``。

    Raises:
        ValueError: 間隔の制約で ``n`` 個そろわないとき。
    """
    if n < 1:
        raise ValueError(f"n は1以上にしてください: {n}")
    spacing = _Spacing(min_dist)
    chosen = []
    for pixel in _descending_order(scores):
        if spacing.allowed(pixel):
            spacing.take(pixel)
            chosen.append(int(pixel))
            if len(chosen) == n:
                return torch.tensor(chosen, dtype=torch.long)
    raise _shortage(n, len(chosen), min_dist)


def select_pairwise(pair_scores, n, min_dist):
    """クラスの組を順に回り、その組の点数が高い画素を1つずつ取る。

    組 :math:`(0,1), (0,2), \\ldots` の順に、各組の :math:`F_{ij}` の高い順で
    まだ選ばれておらず間隔の制約も満たす画素を1つ取る。これを ``n`` 個に
    なるまで繰り返す。見分けやすい組（例：0と1）に偏らないようにするための方式。

    Args:
        pair_scores (torch.Tensor): ``(組の数, CCD_SIZE**2)`` の点数。
        n (int): 選ぶ画素数。
        min_dist (int): 画素どうしの最小のチェビシェフ距離 [px]。

    Returns:
        torch.Tensor: 選んだ順の画素番号 ``(n,)``、dtype ``int64``。

    Raises:
        ValueError: 間隔の制約で ``n`` 個そろわないとき。
    """
    if n < 1:
        raise ValueError(f"n は1以上にしてください: {n}")
    orders = [_descending_order(row) for row in torch.as_tensor(pair_scores)]
    positions = [0] * len(orders)
    spacing = _Spacing(min_dist)
    chosen = []
    while len(chosen) < n:
        progressed = False
        for pair, order in enumerate(orders):
            while positions[pair] < len(order) and not spacing.allowed(order[positions[pair]]):
                positions[pair] += 1
            if positions[pair] == len(order):
                continue
            pixel = int(order[positions[pair]])
            spacing.take(pixel)
            chosen.append(pixel)
            progressed = True
            if len(chosen) == n:
                break
        if not progressed:
            raise _shortage(n, len(chosen), min_dist)
    return torch.tensor(chosen, dtype=torch.long)


def _half_width(profile):
    """原点で1に正規化した自己相関の片側プロファイルから、半値全幅を求める。"""
    below = np.nonzero(profile < 0.5)[0]
    if below.size == 0:
        return float("nan")
    k = int(below[0])
    # k−1 と k の間を線形補間して 0.5 を切る位置を求める。
    lag = (k - 1) + (profile[k - 1] - 0.5) / (profile[k - 1] - profile[k])
    return float(2 * lag)


def speckle_size(features, max_images=100):
    """強度の自己相関の半値全幅 [px] を求める（スペックルの大きさの目安）。

    画像ごとに平均を引いた強度の2次元自己相関をFFTで求めて平均し、原点で1に
    正規化する。行方向と列方向の半値全幅の平均を返す。間隔 ``min_dist`` を
    決め直すときの根拠としてログに残すためのもの。

    Args:
        features (torch.Tensor): ``(画像数, CCD_SIZE**2)`` の強度。
        max_images (int): 計算に使う先頭の画像数。

    Returns:
        float: 半値全幅 [px]。求められなければ ``nan``。
    """
    size = config.CCD_SIZE
    images = torch.as_tensor(features)[:max_images].detach().to("cpu", torch.float64)
    images = images.reshape(-1, size, size)
    images = images - images.mean(dim=(1, 2), keepdim=True)
    spectrum = torch.fft.rfft2(images, s=(2 * size, 2 * size))
    correlation = torch.fft.irfft2(spectrum.abs() ** 2, s=(2 * size, 2 * size)).mean(dim=0)
    if correlation[0, 0] <= 0:
        return float("nan")
    correlation = (correlation / correlation[0, 0]).numpy()
    widths = [_half_width(correlation[0, :size]), _half_width(correlation[:size, 0])]
    widths = [w for w in widths if not math.isnan(w)]
    return float(np.mean(widths)) if widths else float("nan")


@dataclass
class Selection:
    """1つの方式で選んだ結果。

    Attributes:
        method (str): 方式名。
        columns (torch.Tensor): 選んだ順の画素番号 ``(n,)``。
        selection_phase_seed (int or None): 選ぶのに使った初期TPのシード。
            撮影しない方式（``random``・``optimized``）では ``None``。
        scores (torch.Tensor or None): 選ぶのに使った初期TPでの全画素の
            :math:`F(p)`。撮影しない方式では ``None``。
        speckle_px (float or None): その強度から求めたスペックルの大きさ [px]。
    """

    method: str
    columns: torch.Tensor
    selection_phase_seed: int | None = None
    scores: torch.Tensor | None = field(default=None, repr=False)
    speckle_px: float | None = None


class InitialTpSelector:
    """1つの試行について、方式ごとの画素を選ぶ。

    初期TPごとの強度と点数を覚えておくので、同じ試行で方式や画素数を変えても
    撮影は初期TP1つにつき1回で済む。

    Args:
        optical (~modules_basic.optics.OpticalSystem): 光学系。
        images (torch.Tensor): 選ぶのに使う画像（:func:`selection_images`）。
        labels (torch.Tensor): そのラベル。
        trial (~modules_basic.trials.Trial): 試行。
        min_dist (int): ``fisher_dist``・``fisher_pair``・``fisher_mismatch`` の間隔 [px]。
        mismatch_seed_offset (int): ``fisher_mismatch`` の初期TPシードのずれ。
        batch_size (int): 1回に光学系へ渡す画像数。
        optimized_columns (Sequence[int], optional): ``optimized`` 方式の座標。
    """

    def __init__(self, optical, images, labels, trial, *, min_dist,
                 mismatch_seed_offset, batch_size, optimized_columns=None):
        self.optical = optical
        self.images = images
        self.labels = labels
        self.trial = trial
        self.min_dist = int(min_dist)
        self.mismatch_seed_offset = int(mismatch_seed_offset)
        self.batch_size = batch_size
        self.optimized_columns = optimized_columns
        self._features = {}
        self._scores = {}
        self._pair_scores = {}
        self._speckle = {}

    def features(self, phase_seed):
        """初期TP ``phase_seed`` で撮った全画素の強度 ``(画像数, CCD_SIZE**2)``。"""
        if phase_seed not in self._features:
            self._features[phase_seed] = capture_feature_pool(
                self.optical, self.images, initial_phase(phase_seed), self.batch_size)
        return self._features[phase_seed]

    def scores(self, phase_seed):
        """初期TP ``phase_seed`` での全画素の :math:`F(p)`。"""
        if phase_seed not in self._scores:
            self._scores[phase_seed] = fisher_scores(self.features(phase_seed), self.labels)
        return self._scores[phase_seed]

    def pair_scores(self, phase_seed):
        """初期TP ``phase_seed`` でのクラスの組ごとの :math:`F_{ij}(p)`。"""
        if phase_seed not in self._pair_scores:
            self._pair_scores[phase_seed] = pairwise_fisher_scores(
                self.features(phase_seed), self.labels)
        return self._pair_scores[phase_seed]

    def speckle(self, phase_seed):
        """初期TP ``phase_seed`` の強度から求めたスペックルの大きさ [px]。"""
        if phase_seed not in self._speckle:
            self._speckle[phase_seed] = speckle_size(self.features(phase_seed))
        return self._speckle[phase_seed]

    def phase_seed_for(self, method):
        """方式 ``method`` が選ぶのに使う初期TPのシード（撮影しない方式は ``None``）。"""
        if method == "fisher_mismatch":
            return self.trial.phase_seed + self.mismatch_seed_offset
        if method in FISHER_METHODS:
            return self.trial.phase_seed
        return None

    def select(self, method, n):
        """方式 ``method`` で ``n`` 個の画素を選ぶ。

        Raises:
            ValueError: 方式名が不明なとき、``optimized`` の座標が無い・数が
                合わないとき、間隔の制約で ``n`` 個そろわないとき。
        """
        if method not in METHODS:
            raise ValueError(f"不明な方式です: {method}（使えるもの: {', '.join(METHODS)}）")
        if method == "random":
            columns = subset_columns(config.CCD_SIZE ** 2, n, self.trial.pixel_seed)
            return Selection(method, columns)
        if method == "optimized":
            if self.optimized_columns is None:
                raise ValueError("optimized 方式には段階2の採用マスクが必要です（--optimized-mask）")
            columns = torch.tensor(list(self.optimized_columns), dtype=torch.long)
            if len(columns) != n:
                raise ValueError(
                    f"段階2の採用マスクは {len(columns)} 画素で、指定の {n} 画素と違います")
            return Selection(method, columns)

        seed = self.phase_seed_for(method)
        if method == "fisher_pair":
            columns = select_pairwise(self.pair_scores(seed), n, self.min_dist)
        else:
            min_dist = 0 if method == "fisher_top" else self.min_dist
            columns = select_dispersed(self.scores(seed), n, min_dist)
        return Selection(method, columns, seed, self.scores(seed), self.speckle(seed))


def select_columns(method, *, optical, images, labels, trial, n, min_dist,
                   mismatch_seed_offset=None, batch_size=None, optimized_columns=None):
    """方式名から画素番号を選ぶ（1回だけ選ぶときの入口）。

    同じ試行で方式や画素数を変えて何度も選ぶときは、撮影を使い回せる
    :class:`InitialTpSelector` を使う。

    Args:
        method (str): :data:`METHODS` のどれか。
        optical (~modules_basic.optics.OpticalSystem): 光学系。
        images (torch.Tensor): 選ぶのに使う画像。
        labels (torch.Tensor): そのラベル。
        trial (~modules_basic.trials.Trial): 試行。
        n (int): 選ぶ画素数。
        min_dist (int): 間隔 [px]。
        mismatch_seed_offset (int, optional): 省略すると
            :data:`~modules_basic.config.SELECTION_MISMATCH_SEED_OFFSET`。
        batch_size (int, optional): 省略すると
            :data:`~modules_basic.config.PIXEL_JOINT_TP_EVAL_BATCH_SIZE`。
        optimized_columns (Sequence[int], optional): ``optimized`` 方式の座標。

    Returns:
        Selection: 選んだ画素番号と、選ぶのに使った点数。
    """
    selector = InitialTpSelector(
        optical, images, labels, trial,
        min_dist=min_dist,
        mismatch_seed_offset=(config.SELECTION_MISMATCH_SEED_OFFSET
                              if mismatch_seed_offset is None else mismatch_seed_offset),
        batch_size=config.PIXEL_JOINT_TP_EVAL_BATCH_SIZE if batch_size is None else batch_size,
        optimized_columns=optimized_columns,
    )
    return selector.select(method, n)
