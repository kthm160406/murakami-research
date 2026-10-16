r"""SPSA のゲイン列と摂動ベクトルの生成。

c-SPSA アルゴリズムの数学的定義をこのモジュールにまとめる。

標準 SPSA の勾配推定
--------------------
摂動ベクトル :math:`\Delta_k \in \{-1, +1\}^p`\ （各成分が独立に等確率）に対し、

.. math::

    \hat{g}_k(W) = \frac{L(W + c_k \Delta_k) - L(W - c_k \Delta_k)}{2 c_k}
                   \cdot \Delta_k^{-1}

:math:`\Delta_k` の各成分が :math:`\pm 1` なので
:math:`\Delta_{k,i}^{-1} = \Delta_{k,i}` であり、実装上は要素ごとの積になる。
この推定量は期待値として真の勾配方向を向く。

c-SPSA への拡張
---------------
本実装は標準 SPSA を2点で変更している。

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 変更
     - 内容
   * - **クラスタ化**
     - 全画素を同時摂動せず、1回の更新で1クラスタの画素だけを摂動する。
       探索を局所化し更新方向の分散を下げる。
   * - **片側差分**
     - :math:`L(W+c_k\Delta)` と :math:`L(W)` の2点を使う
       (:math:`L(W-c_k\Delta)` を測らない)。測定回数を削減でき、
       :math:`L(W)` は精度計算にも再利用できる。

1ステップの完全な更新式
-----------------------
ステップ番号を :math:`k`、バッチを :math:`\mathcal{B}` とする。

**Step 1: ゲインとクラスタの決定**

.. math::

    a_k = \frac{A_0}{(A+k+1)^\alpha}, \quad
    c_k = \frac{C_0}{(k+1)^\gamma}, \quad
    m_k = \mathrm{ClusterScheduler.pick}(\mathrm{acc})

**Step 2: 現在位相での損失**

.. math::

    \phi^0 = X_{\mathcal{B}} + Q(W_k), \qquad
    I^0 = \mathcal{O}(\phi^0), \qquad
    L^0 = \mathrm{CE}\bigl(f(I^0), y_{\mathcal{B}}\bigr)

ここで :math:`X_\mathcal{B}` はバッチ画像の位相、
:math:`Q(\cdot)` は :func:`~modules_basic.optics.quantize_phase`、
:math:`\mathcal{O}(\cdot)` は :meth:`~modules_basic.optics.OpticalSystem.capture`、
:math:`f(\cdot)` はMLP分類器、:math:`\mathrm{CE}` は CrossEntropyLoss。

**Step 3: 摂動位相での損失**

.. math::

    \phi^+ = X_{\mathcal{B}} + Q(W_k + c_k \Delta_k), \qquad
    I^+ = \mathcal{O}(\phi^+), \qquad
    L^+ = \mathrm{CE}\bigl(f(I^+), y_{\mathcal{B}}\bigr)

摂動は量子化の **内側** (:math:`Q(W_k + c_k\Delta_k)`) で加えられる。

**Step 4: 勾配推定（片側差分）とクリップ**

.. math::

    \hat{g}_k = \frac{L^+ - L^0}{c_k} \, \Delta_k, \qquad
    \hat{g}_k \leftarrow \mathrm{clip}(\hat{g}_k, -G, +G)

**Step 5: モメンタム付き更新**

.. math::

    v_{k+1} = \mu\, v_k - a_k\, \hat{g}_k, \qquad
    W_{k+1} = W_k + v_{k+1}

:math:`v` に :math:`-a_k \hat g_k` を足し :math:`W` に :math:`+v` を足すので、
全体としては勾配の逆方向（損失が減る向き）に進む通常の勾配降下である。

標準 SPSA との差分
------------------
.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - 項目
     - 標準 SPSA
     - 本実装（c-SPSA）
   * - 摂動範囲
     - 全 :math:`p` 次元
     - 1クラスタ内の画素のみ
   * - 測定点
     - :math:`W \pm c_k\Delta`
     - :math:`W`, :math:`W + c_k\Delta`
   * - 勾配推定
     - :math:`\frac{L^+-L^-}{2c_k}\Delta`
     - :math:`\frac{L^+-L^0}{c_k}\Delta`
   * - 更新
     - :math:`W \leftarrow W - a_k\hat g`
     - モメンタム付き
   * - 勾配クリップ
     - なし
     - あり
"""
import torch

from . import config


def gain_sequences(step):
    r"""ステップ数に応じた SPSA ゲイン :math:`(a_k, c_k)` を返す。

    Spall の標準形（:math:`k = \mathrm{step} + 1`）:

    .. math::

        a_k = \frac{A_0}{(A + k)^{\alpha}}, \qquad
        c_k = \frac{C_0}{k^{\gamma}}

    Args:
        step (int): 0始まりの累積ステップ数
            (:attr:`Trainer.step <modules_basic.trainer.Trainer>`)。
            エポックを跨いで連続して増加する。

    Returns:
        tuple[float, float]: ``(ak, ck)``

        * ``ak`` — 位相の更新ステップ幅
        * ``ck`` — 摂動の大きさ [rad]

    Examples:
        現在の設定値での具体的な数値:

        .. list-table::
           :header-rows: 1
           :widths: 34 33 33

           * - ``step``
             - :math:`a_k`
             - :math:`c_k`
           * - 0
             - 0.1180
             - 0.1500
           * - 10
             - 0.0800
             - 0.1177
           * - 100
             - 0.0294
             - 0.0941
           * - 1000
             - 0.0078
             - 0.0747

    Note:
        :math:`c_k` の減衰指数 :math:`\gamma = 0.101` は小さく、
        1000ステップ経っても初期値の約半分にしか減らない。
        これは実機のノイズに対して十分な信号（損失差）を得続けるため。
        一方 :math:`a_k` は同区間で約1/15に減衰する。
    """
    k = step + 1
    ak = config.SPSA_A0 / (config.SPSA_A + k) ** config.SPSA_ALPHA
    ck = config.SPSA_C0 / k ** config.SPSA_GAMMA
    return ak, ck


def cluster_perturbation(shape, cluster_pixels, device):
    r"""選択クラスタの画素だけを :math:`\pm 1` で摂動するベクトルを作る。

    ``torch.randint(0, 2, ...) * 2 - 1`` により :math:`\{0,1\}` を
    :math:`\{-1,+1\}` へ写す。各画素の符号は独立・等確率（ベルヌーイ分布）で、
    SPSA が要求する「零平均・対称・有界な逆モーメント」を満たす標準的な選択。

    Args:
        shape (torch.Size): 生成する摂動ベクトルの形状。``W.shape`` を渡す。
        cluster_pixels (list[int]): 摂動対象の flatten 画素インデックス。
        device (torch.device): 配置デバイス。

    Returns:
        torch.Tensor: ``shape`` のテンソル。クラスタ内画素は :math:`\pm 1`、
        **クラスタ外画素は 0**。

    Note:
        非ゼロ成分がクラスタ内画素だけなので、位相更新は
        そのクラスタの画素しか変化させない。現在の設定（3クラスタ）では
        全16384画素のうち1回あたり約5000〜5700画素のみが動く。
    """
    delta = torch.zeros(shape, device=device).flatten()
    # 符号はCPUの乱数で引いてから移す。同じシードでもCPUとGPUでは乱数列が違うため、
    # デバイスで引くとGPU機とCPU機で同じ試行の学習の道筋が変わってしまう。
    signs = (torch.randint(0, 2, (len(cluster_pixels),)) * 2 - 1).to(device)
    delta[torch.tensor(cluster_pixels, device=device)] = signs.float()
    return delta.reshape(shape)
