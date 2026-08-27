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
1エポックの訓練枚数      ``TRAIN_SIZE_PER_CLASS × NUM_CLASSES``             600枚
1エポックのバッチ数      ``ceil(訓練枚数 / BATCH_SIZE)``                    38
テスト総枚数             ``TEST_SIZE_PER_CLASS × NUM_CLASSES``              200枚
1エポックのショット数    ``2 × 訓練枚数``                                   1200
学習全体のショット数     ``2 × 訓練枚数 × EPOCHS``                          6000
分類器の入力次元         ``NUM_CLASSES × PIXELS_PER_CLASS``                 60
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
MODE = "real"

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

# ============================================================
# 分類タスク（MNIST）
# ============================================================

#: 使用するクラス数。MNIST の数字 ``0, 1, ..., NUM_CLASSES-1`` を使う。
NUM_CLASSES = 2

#: 1クラスあたりの訓練枚数。**毎エポック再サンプリングされる**。
TRAIN_SIZE_PER_CLASS = 300

#: 1クラスあたりのテスト枚数。実行を通じて固定。
TEST_SIZE_PER_CLASS = 100

#: ミニバッチサイズ。
BATCH_SIZE = 16

#: 学習エポック数。
EPOCHS = 5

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

#: 位相更新のモメンタム係数 :math:`\mu`。
MOMENTUM = 0.90

#: 推定勾配の要素ごとのクリッピング上限。``None`` で無効。
#:
#: 推定勾配は :math:`(L^+ - L^0)/c_k` という割り算を含むため、
#: :math:`c_k` が小さいときに値が発散しやすい。その保護が目的。
GRAD_CLIP = 2.0

# ============================================================
# ピクセル選択と線形分類器
# ============================================================

#: 1クラスに割り当てる CCD 画素数。クラス間で重複しない。
#: 分類器の入力次元は ``NUM_CLASSES × PIXELS_PER_CLASS`` になる。
PIXELS_PER_CLASS = 30

#: 線形分類器（Adam）の学習率。
CLASSIFIER_LR = 1e-3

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
