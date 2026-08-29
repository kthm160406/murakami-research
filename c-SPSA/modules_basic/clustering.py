"""SLM画素のクラスタリングと、更新対象クラスタの選択。

c-SPSA では SLM の全画素を一度に摂動する代わりに、画素を性質の近い
クラスタに分けて「1回の更新で1クラスタだけ」を摂動する。
これにより探索が局所化され、更新方向の分散が下がる。
"""
import hashlib

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from . import config


def build_clusters(phase):
    """SLM画素を :data:`~modules_basic.config.NUM_CLUSTERS` 個のクラスタに分ける。

    各画素について4次元の特徴ベクトルを作り、KMeans で分割する。

    ==== ======================== ==========================
    #    特徴                     意味
    ==== ======================== ==========================
    1    :math:`W_{ij}`           現在の位相値
    2    :math:`i / H`            縦方向の位置
    3    :math:`j / W`            横方向の位置
    4    中心からの距離（二乗）   中心・周辺の区別
    ==== ======================== ==========================

    ``MinMaxScaler`` で各次元を ``[0, 1]`` に正規化してから KMeans に渡す。
    これは特徴4（値域が :math:`10^4` オーダー）が距離計算を支配するのを防ぐため。

    Args:
        phase (torch.Tensor): 現在の位相パターン ``(H, W)``。

    Returns:
        list[list[int]]: 長さ :data:`~modules_basic.config.NUM_CLUSTERS` のリスト。
        各要素はそのクラスタに属する **flatten 後の画素インデックス** のリスト。

    Note:
        ``random_state=CLUSTER_KMEANS_SEED`` で固定しているため、同じ初期位相なら
        常に同じ分割になる。

        初期位相は一様乱数なので特徴1は空間構造を持たない。そのため実質的に
        特徴2〜4（空間座標）が支配的となり、同心円状・領域分割状の
        クラスタができる傾向がある。クラスタサイズは均等にはならない。

        この関数は :meth:`Trainer.__init__ <modules_basic.trainer.Trainer>`
        で **1回だけ** 呼ばれる。学習が進んで ``W`` が変化してもクラスタは
        初期のまま固定される（先輩版にある「精度停滞時のクラスタ再構築」は
        基本版には含めていない）。
    """
    h, w = phase.shape
    values = phase.detach().cpu().numpy().ravel()
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    features = np.stack([
        values,
        rows.ravel() / h,
        cols.ravel() / w,
        ((rows - h / 2) ** 2 + (cols - w / 2) ** 2).ravel(),  # 中心からの距離
    ], axis=1)
    features = MinMaxScaler().fit_transform(features)

    labels = KMeans(
        n_clusters=config.NUM_CLUSTERS,
        random_state=config.CLUSTER_KMEANS_SEED,
        n_init=10,
        max_iter=200,
    ).fit_predict(features)

    return [np.where(labels == k)[0].tolist() for k in range(config.NUM_CLUSTERS)]


def cluster_partition_id(clusters, n_pixels):
    """クラスタ所属を比較するための短いSHA-256識別子を返す。

    クラスタサイズが同じでも所属画素が異なる場合があるため、flatten後の各画素に
    クラスタ番号を割り当てた配列全体から識別子を計算する。
    """
    assignments = np.full(n_pixels, -1, dtype=np.int32)
    for cluster_id, indices in enumerate(clusters):
        assignments[np.asarray(indices, dtype=np.int64)] = cluster_id
    if np.any(assignments < 0):
        raise ValueError("どのクラスタにも所属していないSLM画素があります")
    return hashlib.sha256(assignments.tobytes()).hexdigest()[:16]


class ClusterScheduler:
    r"""次に摂動するクラスタを決めるスケジューラ。

    多腕バンディットの :math:`\varepsilon`-greedy と同じ考え方で、
    「損失が大きい＝伸びしろのある」クラスタを優先しつつ、
    一定確率でランダム選択を混ぜて特定クラスタへの偏りを防ぐ。

    Attributes:
        n (int): クラスタ数。
        total_loss (numpy.ndarray): クラスタごとの累積損失 ``(NUM_CLUSTERS,)``。
        count (numpy.ndarray): クラスタごとの選択回数 ``(NUM_CLUSTERS,)``。

    Note:
        状態は学習全体を通じて累積し、リセットされない。
    """

    def __init__(self):
        n = config.NUM_CLUSTERS
        self.n = n
        self.total_loss = np.zeros(n)
        self.count = np.zeros(n)

    def pick(self, accuracy):
        """次に摂動するクラスタの番号を返す。

        .. list-table::
           :header-rows: 1
           :widths: 45 35 20

           * - 条件
             - 動作
             - 確率
           * - ``accuracy < 30``\\ （ウォームアップ）
             - 一様ランダム選択
             - —
           * - 未選択のクラスタが残っている
             - 一様ランダム選択
             - —
           * - 上記以外 かつ 乱数 < 0.1
             - 一様ランダム（探索）
             - 10%
           * - 上記以外
             - ``argmax(mean_loss)``
             - 90%

        Args:
            accuracy (float): そのエポックの現時点までの訓練精度 [%]。

        Returns:
            int: クラスタ番号。

        Note:
            ``mean_loss[k] = total_loss[k] / count[k]`` が大きいクラスタは
            「まだ損失が高い状態で選ばれている」＝改善余地があるとみなす。
        """
        warmup = accuracy < 30 or not np.all(self.count > 0)
        if warmup or np.random.rand() < 0.1:
            return np.random.randint(self.n)

        mean_loss = self.total_loss / (self.count + 1e-8)
        return int(np.argmax(mean_loss))

    def report(self, cluster_id, loss):
        """クラスタを使った更新の損失を記録する。

        Args:
            cluster_id (int): :meth:`pick` が返したクラスタ番号。
            loss (float): そのバッチの損失。摂動前の :math:`L^0` を渡す
                （摂動後の :math:`L^+` ではない）。
        """
        self.total_loss[cluster_id] += loss
        self.count[cluster_id] += 1
