"""c-SPSA による光学的ニューラルネットワークの基本動作確認。

散乱媒質を透過する光を計算資源として用いる光学的ニューラルネットワークにおいて、
SLM（空間光変調器）に表示する位相パターンを **c-SPSA**
(cluster-wise Simultaneous Perturbation Stochastic Approximation) で最適化し、
MNIST手書き数字の分類が成立することを確認する。

なぜ SPSA を使うのか
--------------------
最適化対象は SLM 位相 :math:`W \\in \\mathbb{R}^{128 \\times 128}`\\ （16384次元）である。
損失は光学系（実機カメラ）を経由して測るため、次の性質を持つ。

* **微分不可能** — 光学系は解析的な計算グラフを持たない
* **測定コストが高い** — 1回の評価に SLM 書き換えとカメラ露光が必要
* **ノイズを含む** — ショットノイズ、振動、熱ドリフト

有限差分では次元数 :math:`p = 16384` に対し1ステップあたり :math:`p` 回以上の
測定が必要で現実的でない。SPSA は全次元を同時にランダム摂動することで、
次元数によらず **2回** の測定で勾配を推定する。

2つの学習対象
-------------
本パッケージには独立した2つの最適化がある。

.. list-table::
   :header-rows: 1
   :widths: 20 30 25 25

   * - 対象
     - 実体
     - 最適化手法
     - 勾配
   * - SLM位相 ``W``
     - ``(SLM_SIZE, SLM_SIZE)``
     - c-SPSA
     - 片側差分による推定
   * - MLP分類器
     - 選択画素 → ``Linear`` / ``BatchNorm`` / ``ReLU`` / ``Dropout``
     - Adam
     - 誤差逆伝播（厳密）

光学系を挟むため ``W`` には逆伝播が届かない。一方、分類器はカメラ強度を
入力とする通常の PyTorch モジュールなので普通に逆伝播できる。
この2つを **同一バッチ内で交互に** 更新する。

処理の流れ
----------
.. code-block:: text

    MNIST画像 (位相 [0, π])
              +
    SLM位相 W (256階調に量子化)
              ↓
    合成位相 φ = image + quantize_phase(W)
              ↓
    光学系: exp(iφ) → 散乱 → |·|²
              ↓
    カメラ強度 (B, 128, 128)  画像ごとに [0, 10] 正規化
              ↓
    クラス専用ピクセル抽出 (学習開始前にランダム割当)
              ↓
    MLP分類器 → CrossEntropyLoss

モジュール構成
--------------
.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - モジュール
     - 役割
   * - :mod:`~modules_basic.config`
     - 全ハイパーパラメータと実行モード
   * - :mod:`~modules_basic.optics`
     - 光学系（MATLAB実機 / TMシミュレーション）
   * - :mod:`~modules_basic.datasets`
     - MNISTの読み込みと位相符号化
   * - :mod:`~modules_basic.execution_log`
     - ターミナル出力と例外のテキストログ保存
   * - :mod:`~modules_basic.clustering`
     - SLM画素のクラスタ分割と更新クラスタ選択
   * - :mod:`~modules_basic.coordinate_optimization`
     - 固定入力数に対するCCD座標の組合せベイズ最適化
   * - :mod:`~modules_basic.optimization_result`
     - ピクセル最適化ログから固定TP評価条件を自動復元
   * - :mod:`~modules_basic.spsa`
     - SPSAゲイン列と摂動ベクトル
   * - :mod:`~modules_basic.classifier`
     - MLP分類器と特徴抽出
   * - :mod:`~modules_basic.pixel_selection`
     - クラス専用ピクセルの選択
   * - :mod:`~modules_basic.pixel_optimization`
     - 学習済み位相を固定したMLP入力ピクセル数のTPE探索
   * - :mod:`~modules_basic.real_evaluation`
     - 保存済み位相を固定した実機撮影・MLP再学習・最終評価
   * - :mod:`~modules_basic.trainer`
     - c-SPSA学習ループ
   * - :mod:`~modules_basic.visualize`
     - 図の生成と保存
   * - :mod:`~modules_basic.inspection`
     - 学習済み位相パターンの要約と可視化

設計方針として :mod:`~modules_basic.config` は他のどのモジュールにも依存しない。
各モジュールは ``from . import config`` で設定を参照し、
設定値をコンストラクタ引数として引き回さない。

実行方法
--------
実行コマンドはプロジェクトルートの ``README.md`` にまとめてある。
実行モードは :data:`modules_basic.config.MODE` で切り替える。
``"sim"`` は PC 単体で完結し、``"real"`` は MATLAB 経由で実機を制御する。

既知の制約
----------
* ランダム TM を使う ``sim`` モードでは ``SLM_SIZE == CCD_SIZE`` が必要
* クラスタは学習開始時に1回だけ構築され、以降固定される
* ``best_accuracy`` は訓練精度であり、テスト精度ではない
* :meth:`~modules_basic.trainer.Trainer.predict` は全テスト画像を1バッチで撮影する
* 実機では ``intensity.npy`` の保存先が MATLAB 側にハードコードされている
"""
