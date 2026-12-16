"""実験設定の一元管理。

ハイパーパラメータはすべてこのモジュールで定義し、他モジュールは
``from . import config`` で参照する。設定値をコンストラクタ引数として
引き回さないことで、どこを変えれば挙動が変わるかを1箇所に集約している。

このモジュールは他のどのモジュールにも依存しない（``pathlib`` と ``torch`` のみ）。

実行モード
----------
:data:`MODE` で光学系の実体を切り替える。

============ ==========================================================
値           意味
============ ==========================================================
``"real"``   MATLAB Engine 経由で SLM・カメラ実機を制御する
``"sim"``    透過行列(TM)との行列積で光伝搬を模擬する（PC単体で完結）
============ ==========================================================

:class:`~modules_basic.optics.OpticalSystem` がこの値を検査し、
上記以外なら :exc:`ValueError` を送出する。

派生する量
----------
現在の設定値から計算される主な量は次のとおり。

======================== ================================================== ========
量                       式                                                 結果
======================== ================================================== ========
1エポックの訓練枚数      ``TRAIN_SIZE_PER_CLASS × NUM_CLASSES``             1200枚
1エポックのバッチ数      ``ceil(訓練枚数 / BATCH_SIZE)``                    75
テスト総枚数             ``TEST_SIZE_PER_CLASS × NUM_CLASSES``              3920枚
1エポックのショット数    ``2 × 訓練枚数``                                   2400
学習全体のショット数     ``2 × 訓練枚数 × EPOCHS``                          48000
分類器の入力次元         ``MLP_INPUT_PIXELS``                                120
======================== ================================================== ========

「1バッチにつき2ショット」なのは、片側差分のために現在位相 :math:`L^0` と
摂動位相 :math:`L^+` の2点を測るため。

実行時の注意
------------
設定値は実行時に外部から上書きできる（テストが ``config.SLM_SIZE = 32`` の
ように書き換える運用）。ただし :data:`RESULTS_DIR` は import 時に確定するため、
後から :data:`SLM_SIZE` を変えてもディレクトリ名には反映されない。
"""
import os
from datetime import datetime
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent  # c-SPSA/

# ============================================================
# 実行モード
# ============================================================

#: 実行モード。``"real"`` は MATLAB 経由で実機を制御し、
#: ``"sim"`` は透過行列との行列積で光伝搬を模擬する。
MODE = "sim"

# ============================================================
# デバイス
# ============================================================

#: 計算デバイス。CUDA が使えれば自動で GPU を選ぶ。import 時に一度だけ評価される。
#: 画像・位相・強度・分類器はすべてこのデバイス上に置かれる
#: （例外として :class:`~modules_basic.pixel_selection.IntensityRecorder` は
#: メモリ節約のため CPU へ退避する）。
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 光学系
# ============================================================

#: SLM に表示する位相パターンの一辺 [px]。MNIST 画像もこのサイズにリサイズされる。
SLM_SIZE = 128

#: カメラで取得する強度画像の一辺 [px]。
CCD_SIZE = 128

#: **realモード用** MATLAB の作業フォルダ。
#:
#: ``matlab_init.m`` と ``slm_camera_sync_realimag_phase4.m`` があるディレクトリ。
#: 起動時にこのフォルダと ``npy-matlab/`` を MATLAB の検索パスへ追加する。
#:
#: SLM のディスプレイ番号 (DispNum)・カメラの露光設定・SLM ライブラリのパスは
#: すべて ``matlab_init.m`` 側が持つ。Python 側からは触らない。
#:
#: 場所は PC ごとに異なるため、環境変数 ``CSPSA_MATLAB_DIR`` で上書きできる。
#: 未設定なら実験用 PC の既定パスを使う。
#:
#: .. code-block:: powershell
#:
#:    $env:CSPSA_MATLAB_DIR = "D:\\path\\to\\vscode_matlab"
#:
#: .. warning::
#:    撮影結果 ``intensity.npy`` の保存先は
#:    ``slm_camera_sync_realimag_phase4.m`` の中で
#:    ``save_dir = 'C:\\Users\\takab\\Desktop\\vscode_matlab';`` と
#:    ハードコードされている。この値を変更する場合は ``.m`` 側の
#:    ``save_dir`` も合わせて変更しないと、Python 側が結果を見つけられず
#:    タイムアウトする。
MATLAB_DIR = Path(
    os.environ.get("CSPSA_MATLAB_DIR", r"C:\Users\takab\Desktop\vscode_matlab")
)

#: **simモード用** 実測透過行列の置き場所。
#:
#: ``real_TM_Nslm{S}_Nccd{C}.npy`` と ``imag_TM_Nslm{S}_Nccd{C}.npy`` を探す。
#: 両方が揃っていない場合はランダム TM を生成するため、ファイルが無くても実行できる。
#: :data:`SLM_SIZE` と :data:`CCD_SIZE` がファイル名に埋め込まれる点に注意。
TM_DIR = PROJECT_DIR / "data" / "TM"

#: 実測TMが無いとき、ランダムTMで探索・比較を進めてよいか。
#:
#: 段階1〜3のスクリプトは、既定では実測TMが無ければ止まる。ランダムTMは
#: 実行のたびに別の行列になるため、TMの無いPCで実行したり再開したりすると、
#: 光学系の違う結果が気づかないまま混ざるからである。テストで使う。
ALLOW_RANDOM_TM = False

# ============================================================
# 分類タスク（MNIST）
# ============================================================

#: 使用するクラス数。MNIST の数字 ``0, 1, ..., NUM_CLASSES-1`` を使う。
NUM_CLASSES = 4

#: 1クラスあたりの訓練枚数。**毎エポック再サンプリングされる**。
TRAIN_SIZE_PER_CLASS = 300

#: 1クラスあたりのテスト枚数。実行を通じて固定。
TEST_SIZE_PER_CLASS = 980

#: ミニバッチサイズ。
BATCH_SIZE = 16

#: 学習エポック数。
EPOCHS = 20

# ============================================================
# SPSAゲイン列
# ============================================================

#: ゲイン列の安定化定数 :math:`A`。初期のステップ幅が過大になるのを防ぐ。
SPSA_A = 10

#: 更新ステップ幅の減衰指数 :math:`\alpha`。Spall 推奨値。
SPSA_ALPHA = 0.602

#: 摂動幅の減衰指数 :math:`\gamma`。Spall 推奨値。小さいため摂動幅は長く保たれる。
SPSA_GAMMA = 0.101

#: 更新ステップ幅の初期スケール :math:`A_0`。
SPSA_A0 = 0.5

#: 摂動幅の初期スケール :math:`C_0`。
#:
#: .. note::
#:    実機ではこの値が小さすぎると、摂動による強度変化が測定ノイズに
#:    埋もれて勾配推定が破綻する。実測では ``C_0 = 0.15`` のとき
#:    摂動信号 0.214 に対しノイズ床 0.152（SNR 1.41）と余裕が少ない。
#:    学習が振動する場合はこの値を大きくすることを検討する。
SPSA_C0 = 0.15

# ============================================================
# c-SPSA（クラスタ単位の摂動）
# ============================================================

#: SLM 画素を分けるクラスタ数。1回の更新で1クラスタだけを摂動する。
#: ``1`` にすると全画素を同時摂動する通常の SPSA に退化する。
NUM_CLUSTERS = 3

#: 通常学習でTPを初期化する乱数シード。
#: 同じ値なら初期TPが一致するため、ピクセル座標だけを変えた比較でも
#: :data:`NUM_CLUSTERS` によるクラスタ分割を同一にできる。
#: ``None`` にすると従来どおり実行ごとに異なる初期TPを使う。
INITIAL_PHASE_SEED = 20260829

#: KMeansによるクラスタ分割の乱数シード。
#: 同じ初期TP・SLMサイズ・クラスタ数・この値なら、分割は同一になる。
CLUSTER_KMEANS_SEED = 42

#: 位相更新のモメンタム係数 :math:`\mu`。
MOMENTUM = 0.90

#: 推定勾配の要素ごとのクリッピング上限。``None`` で無効。
#:
#: 推定勾配は :math:`(L^+ - L^0)/c_k` という割り算を含むため、
#: :math:`c_k` が小さいときに値が発散しやすい。その保護が目的。
GRAD_CLIP = 2.0

# ============================================================
# ピクセル選択とMLP分類器
# ============================================================

#: 通常のc-SPSA学習でMLPへ入力するCCDピクセルの**合計数**。
#: 全CCD画素から重複なくランダムに選択する。
MLP_INPUT_PIXELS = 120

#: MLPへ入力する固定CCDピクセルのflatten後インデックス。
#: ``None`` なら従来どおりランダム選択する。座標最適化の出力を貼り付ける場合は、
#: ``MLP_INPUT_PIXELS`` と同じ要素数のタプルを指定する。
MLP_PIXEL_INDICES = None

#: ランダムCCDピクセル選択のシード。``None`` なら実行ごとに別のランダム座標。
#: クラスタ分割には影響しないため、ランダム基準を複数回試す場合も
#: :data:`INITIAL_PHASE_SEED` が同じなら、クラスタ分割は共通になる。
PIXEL_SELECTION_SEED = None

#: MLPの隠れ層。空のタプル ``()`` にすると単層線形分類器へ退化する。
CLASSIFIER_HIDDEN_DIMS = (32, )

#: 各隠れ層のDropout率。``0.0`` で無効。
CLASSIFIER_DROPOUT = 0.0

#: MLP分類器（Adam）の学習率。
CLASSIFIER_LR = 1e-3

# ============================================================
# 学習後の入力ピクセル数最適化（optimize_pixels.py）
# ============================================================

#: TPEで探索するMLP入力ノード数 :math:`N_{in}` の下限。
PIXEL_SEARCH_MIN_INPUT_NODES = 1

#: TPEで探索するMLP入力ノード数 :math:`N_{in}` の上限。
PIXEL_SEARCH_MAX_INPUT_NODES = 120

#: Optuna TPEの試行数。
PIXEL_SEARCH_TRIALS = 200

#: 探索で要求する平均検証精度。
PIXEL_SEARCH_ACCURACY_THRESHOLD = 0.95

#: 各TPE試行で使用するランダム二値マスクの乱数シード。
#: タプルの要素数が1試行あたりのマスク数になる。
PIXEL_SEARCH_MASK_SEEDS = (100, 200, 300)

#: MLP再学習の最大epoch数。
PIXEL_SEARCH_EPOCHS = 100

#: 検証精度が改善しない場合に学習を打ち切るまでのepoch数。
PIXEL_SEARCH_EARLY_STOPPING_PATIENCE = 10

#: MLP再学習時のミニバッチサイズ。
PIXEL_SEARCH_BATCH_SIZE = 100

#: TPEサンプラーの乱数シード。
PIXEL_SEARCH_SAMPLER_SEED = 777

#: 目標精度未達の候補へ割り当てる評価値。
PIXEL_SEARCH_PENALTY = 99999

#: 固定位相で強度特徴を取得するときの撮影バッチサイズ。
PIXEL_SEARCH_CAPTURE_BATCH_SIZE = BATCH_SIZE

#: 探索用MLPの訓練に使う1クラスあたりの画像数。
PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS = TRAIN_SIZE_PER_CLASS

#: TPEの目的関数に使う1クラスあたりの検証画像数。
PIXEL_SEARCH_VALIDATION_SIZE_PER_CLASS = TEST_SIZE_PER_CLASS

#: TPE探索終了後の最終評価だけに使う1クラスあたりのテスト画像数。
#: MNIST公式テストデータから取得し、探索中は参照しない。
PIXEL_SEARCH_TEST_SIZE_PER_CLASS = TEST_SIZE_PER_CLASS

# ============================================================
# 学習後の入力ピクセル座標最適化（optimize_pixels.py）
# ============================================================

#: 全CCD画素から一様ランダムに評価し、座標の事前情報を作るマスク数。
PIXEL_COORD_FREQUENCY_MASKS = 128

#: 高精度ランダムマスクと通常学習時の座標から絞る候補座標数。
PIXEL_COORD_CANDIDATE_POOL_SIZE = 1024

#: 候補座標内でベイズ代理モデルを作る前に評価する初期マスク数。
PIXEL_COORD_BO_INITIAL_MASKS = 48

#: BayesianRidge代理モデルとUCB獲得関数による逐次提案回数。
PIXEL_COORD_BO_TRIALS = 100

#: 初期ランダムマスクのうち高精度集合として扱う上位割合。
PIXEL_COORD_ELITE_FRACTION = 0.2

#: UCB獲得関数の不確実性項の係数。大きいほど未探索座標を優先する。
PIXEL_COORD_UCB_BETA = 1.5

#: 次マスク候補を1回のBO反復で生成する数。
PIXEL_COORD_PROPOSAL_POOL_SIZE = 1024

#: 頻度事前分布と一様分布の混合率。``1.0`` で頻度事前だけを使う。
PIXEL_COORD_PRIOR_MIX = 0.6

#: 通常学習時の選択座標へ与える事前重み倍率。
PIXEL_COORD_ORIGINAL_PRIOR_WEIGHT = 1.5

#: 座標探索全体の乱数シード。
PIXEL_COORD_RANDOM_SEED = 20260829

#: 全マスクを同一条件で比較するために固定するMLP学習シード。
PIXEL_COORD_MODEL_SEED = 4242

# ============================================================
# TP共同学習モード（候補ごとにTPを学習し直す評価の学習条件）
# ============================================================
#
# エポック数・枚数・バッチサイズは、段階1・2（search_pixel_count.py /
# search_pixel_coordinates.py）と旧方式の optimize_pixels.py --joint-tp で共通。
# 本番（basic_cspsa.py）と同じ条件で候補を学習するため、本番の値を参照する。
#
# 旧方式の optimize_pixels.py の既定はTPを固定し、一度だけ撮影した全CCD画素の特徴プールから
# 候補マスクの列を抜き出して評価する。TPを固定しない場合はこのキャッシュが
# 使えず、候補マスク1つにつき ``basic_cspsa.py`` 1回分の学習が必要になる。
#
# 初期TPは :data:`INITIAL_PHASE_SEED` から生成されるため、全候補で同一の
# 位相・同一のクラスタ分割から学習が始まる。候補間の差はマスクと、
# そのマスクが生む損失を通じたc-SPSAの軌跡だけになる。

#: 候補マスクごとにTPを固定せず、c-SPSAで学習し直すかどうか。
#: コマンドラインの ``--joint-tp`` / ``--no-joint-tp`` で上書きできる。
#:
#: .. warning::
#:    1候補あたりの光学撮影枚数が
#:    ``2 × 訓練枚数 × エポック数 + 検証枚数`` になる。既定値では1回の学習で
#:    51,920枚（CPU 16スレッドで約15.6分）。
PIXEL_JOINT_TP = False

#: 候補1つあたりのc-SPSA学習エポック数。
PIXEL_JOINT_TP_EPOCHS = EPOCHS

#: 候補学習に使う1クラスあたりの訓練枚数。毎エポック再サンプリングされる。
PIXEL_JOINT_TP_TRAIN_SIZE_PER_CLASS = TRAIN_SIZE_PER_CLASS

#: 候補の良否を決める1クラスあたりの検証枚数。MNIST訓練データのうち、
#: 候補学習に使わない範囲から取る。
PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS = TEST_SIZE_PER_CLASS

#: 探索完了後の最終評価だけに使う1クラスあたりのテスト枚数。
#: MNIST公式テストデータから取得し、探索中は参照しない。
PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS = TEST_SIZE_PER_CLASS

#: 候補学習のミニバッチサイズ。
PIXEL_JOINT_TP_BATCH_SIZE = BATCH_SIZE

#: 入力数探索で要求する平均検証精度。
#:
#: :data:`PIXEL_SEARCH_ACCURACY_THRESHOLD` と分けているのは、到達可能な精度が
#: 評価方法でまったく違うため。TP固定時は撮影済み特徴に対してMLPだけを
#: 最大100epoch学習するのに対し、TP共同学習モードでは光学位相ごと
#: :data:`PIXEL_JOINT_TP_EPOCHS` 回だけ学習する。届かない値を設定すると
#: 全試行がペナルティ値になり、TPEが入力数を絞れなくなる。
PIXEL_JOINT_TP_ACCURACY_THRESHOLD = 0.93

#: 検証・テスト撮影を分割するバッチサイズ。大きいほど速いがメモリを使う。
PIXEL_JOINT_TP_EVAL_BATCH_SIZE = 200

#: 候補学習の乱数シード。MLP初期化・バッチ順序・SPSA摂動符号を固定し、
#: 全候補を同一条件で比較するために使う。初期TPは :data:`INITIAL_PHASE_SEED`
#: が決めるため、この値とは独立している。
PIXEL_JOINT_TP_MODEL_SEED = PIXEL_COORD_MODEL_SEED

# --- 旧方式（optimize_pixels.py --joint-tp のTPE探索）の探索規模 ----------
#
# 候補評価回数 = TRIALS × len(MASK_SEEDS)
#              + FREQUENCY_MASKS + BO_INITIAL_MASKS + BO_TRIALS
#              + len(MASK_SEEDS)
# 既定値では 40 + 184 + 1 = 225回。段階1・2の新しいスクリプトは使わない。

#: 入力数TPEの試行数。
PIXEL_JOINT_TP_TRIALS = 40

#: TPE 1試行あたりのマスク乱数シード。要素数がそのまま評価回数の倍率になる。
PIXEL_JOINT_TP_MASK_SEEDS = (100, )

#: 座標の事前情報を作る一様ランダムマスク数。
PIXEL_JOINT_TP_FREQUENCY_MASKS = 96

#: 頻度事前から絞る候補座標数。
PIXEL_JOINT_TP_CANDIDATE_POOL_SIZE = 1024

#: 代理モデルを作る前に評価する初期マスク数。
PIXEL_JOINT_TP_BO_INITIAL_MASKS = 24

#: BayesianRidge代理モデルとUCBによる逐次提案回数。
PIXEL_JOINT_TP_BO_TRIALS = 64

#: 1回のBO反復で生成する未評価候補マスク数。光学撮影は増えない。
PIXEL_JOINT_TP_PROPOSAL_POOL_SIZE = 1024

# ============================================================
# 試行（初期TP・学習の乱数・座標シードの組）
# ============================================================
#
# 試行 i では、初期TP・学習の乱数・座標シードをすべて i から決める
# （modules_basic/trials.py）。同じ候補の中では試行ごとに値が変わり、
# 候補どうしでは同じ試行番号に同じ値を使う。

#: 試行iの初期TPシード = この値 + (i − 1)。試行1は従来の初期TPと同じ。
TRIAL_PHASE_SEED_BASE = INITIAL_PHASE_SEED

#: 試行iの学習シード = この値 + i。
TRIAL_TRAINING_SEED_BASE = 9000

#: 試行iの座標シード = この値 + i。
TRIAL_PIXEL_SEED_BASE = 1000

#: 段階1（ピクセル数の最適化）で各ピクセル数に使う試行。
PIXEL_COUNT_TRIALS = tuple(range(1, 31))

#: 段階2（座標の最適化）で1つのマスクの評価値を出すのに使う試行。
COORD_EVAL_TRIALS = (1, 2, 3)

#: 段階2の最終確認に使う試行。探索に使った試行と重ねない。
COORD_FINAL_TRIALS = tuple(range(31, 41))

#: 段階3（精度比較実験）に使う試行。
COMPARISON_TRIALS = (1, 3, 44, 47, 54, 55, 57, 60, 64, 73)
COMPARISON_ALLOW_SEARCH_OVERLAP = True

# ============================================================
# 段階1: ピクセル数の最適化（search_pixel_count.py / select_pixel_count.py）
# ============================================================
#
# 範囲内の全ピクセル数を学習し終えてから、select_pixel_count.py で要求精度を
# 当てはめて最適なピクセル数を決める。複数のPCで範囲を分けて同時に実行できる。

#: 探索範囲の下限・上限・刻みの既定値。コマンドの --min / --max / --step で変える。
PIXEL_COUNT_MIN = NUM_CLASSES
PIXEL_COUNT_MAX = 120
PIXEL_COUNT_STEP = 8

# ============================================================
# 段階2: ピクセル座標の最適化（search_pixel_coordinates.py）
# ============================================================

#: 絞り込みで、各画素がランダムなマスクに登場する回数の目安。
#: マスク数 = ceil(この値 × CCD画素数 ÷ ピクセル数)。
COORD_SCREEN_APPEARANCES = 20

#: 絞り込み後に、ベイズ最適化で探索する候補画素数。
COORD_CANDIDATE_POOL = 1024

#: 絞り込みのマスクを引く乱数シード。
COORD_SCREEN_SEED = PIXEL_COORD_RANDOM_SEED

#: ベイズ最適化1回あたりの評価マスク数。
COORD_BO_EVALUATIONS = 2000

#: ベイズ最適化の「初期のランダムなマスク : 逐次提案」の比。
#: 2000組なら初期545組・逐次1455組になる。
COORD_BO_INITIAL_RATIO = (24, 64)

#: ベイズ最適化の各回の乱数シード。要素数が回数になる。
COORD_BO_RUN_SEEDS = tuple(PIXEL_COORD_RANDOM_SEED + k for k in range(1, 6))

#: 再度のベイズ最適化に使う、各回の上位マスク数。
COORD_REBO_TOP_PER_RUN = 10

#: 再度のベイズ最適化の評価マスク数（すべて逐次提案）。
COORD_REBO_EVALUATIONS = 1000

#: 再度のベイズ最適化の乱数シード。
COORD_REBO_SEED = PIXEL_COORD_RANDOM_SEED + 100

#: 最終確認で学習し直す上位マスク数。
COORD_FINAL_TOP_MASKS = 10

# ============================================================
# 初期TPの強度で入力ピクセルを選ぶ方式の検証（compare_pixel_selection.py）
# ============================================================
#
# 学習前に初期TPで訓練画像を撮り、Fisher 比の高いCCD画素をMLPの入力にする方式を
# ランダム座標と比べる（c-SPSA/plans/initial_tp_pixel_selection.md）。

#: 実験 E1 に使う試行。どの探索・最終確認にも使っていない連番に固定し、
#: 結果を見てから変えない。
SELECTION_COMPARISON_TRIALS = tuple(range(41, 61))

#: 選ぶのに使う画像の枚数（1クラスあたり）。学習の母集団の各クラス先頭から取る。
SELECTION_IMAGES_PER_CLASS = 300

#: fisher_dist・fisher_pair・fisher_mismatch で、選んだ画素どうしに求める
#: チェビシェフ距離 [px]。先輩版の FISHER_MIN_DIST と同じ値（スペックル約9px）。
SELECTION_MIN_DIST = 10

#: fisher_mismatch で選ぶのに使う初期TPのシード = 試行の初期TPシード + この値。
SELECTION_MISMATCH_SEED_OFFSET = 10000

# ============================================================
# 入出力ディレクトリ
# ============================================================

#: MNIST のダウンロード先。
DATA_DIR = PROJECT_DIR / "data"

#: 全実行結果の親ディレクトリ。
RESULTS_ROOT = PROJECT_DIR / "results"

#: 実行開始時刻（``%Y%m%d_%H%M%S``）。import 時に一度だけ評価される。
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

#: この実行の識別名。例: ``real_Nslm128_Nccd128_20260724_163045``
RUN_NAME = f"{MODE}_Nslm{SLM_SIZE}_Nccd{CCD_SIZE}_{RUN_TIMESTAMP}"

#: この実行の出力先ディレクトリ。
#:
#: :data:`MODE` / :data:`SLM_SIZE` / :data:`CCD_SIZE` と実行開始時刻から
#: 自動生成されるため、実行するたびに新しいディレクトリになり、
#: 過去の結果が上書きされることはない。
#:
#: :data:`RUN_TIMESTAMP` が import 時に確定するので、1回の実行で生成される
#: 図・位相パターンはすべて同じディレクトリに入る。
#: 事前に存在する必要はなく、保存時に ``mkdir(parents=True, exist_ok=True)``
#: で作られる（何も保存しなければ空ディレクトリも残らない）。
RESULTS_DIR = RESULTS_ROOT / RUN_NAME


def find_latest_run_dir(filename=None):
    """``results/`` 直下で最も新しい実行ディレクトリを返す。

    実行ごとにディレクトリが変わるため、過去の結果を後から参照する用途に使う。
    :mod:`script.inspect_phase` が「直近の実行結果」を自動で見つけるために利用する。

    Args:
        filename (str, optional): 指定すると、そのファイルを含むディレクトリだけを
            対象にする。図だけが保存された実行を除外したい場合などに使う。

    Returns:
        pathlib.Path or None: 最終更新時刻が最も新しい実行ディレクトリ。
        該当が1つも無ければ ``None``。

    Examples:
        >>> find_latest_run_dir("W_phase_final.pth")
        WindowsPath('.../results/real_Nslm128_Nccd128_20260727_191631')
    """
    if not RESULTS_ROOT.exists():
        return None
    candidates = [d for d in RESULTS_ROOT.iterdir() if d.is_dir()]
    if filename is not None:
        candidates = [d for d in candidates if (d / filename).exists()]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.stat().st_mtime)
