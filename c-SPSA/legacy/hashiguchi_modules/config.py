"""c-SPSA実験の全ハイパーパラメータとデバイス設定。"""
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# タスク・データ
# ============================================================
TASK = 'mnist'

num_classes    = 2
batch_size     = 32
epochs         = 12
classes_to_use = list(range(num_classes))

SLM_SIZE = 128
CCD_SIZE = 128
TM_PATH  = r"C:\Users\takab\Desktop\vscode_matlab"

train_size_per_class = 300
test_size_per_class  = 100

training_mode = 'real'
USE_MATLAB    = (training_mode == 'real')

# ============================================================
# SPSA
# ============================================================
SPSA_A, SPSA_alpha, SPSA_gamma = 10, 0.602, 0.101
SPSA_a0, SPSA_c0               = 0.5, 0.15
USE_FORWARD_DIFF               = True

# ============================================================
# c-SPSA
# ============================================================
num_clusters          = 3
momentum_coef         = 0.90
feedback_scale        = 1.0
use_gradient_clipping = True
gradient_clip_value   = 2.0

# ============================================================
# ピクセル選択 + 出力層
# ============================================================
NUM_PIXELS_PER_CLASS = 30
OUTPUT_LR            = 1e-3

# ── DNN隠れ層の設定 ──────────────────────────────────────────
HIDDEN_DIMS = [32]

# ── [改良C] Dropout率 ────────────────────────────────────────
DROPOUT_RATE = 0.0
   # 0.0にすると旧挙動と同じ

# ── [改良A] ckコサインアニーリング設定 ───────────────────────
CK_COSINE_CYCLE  = 200   # 周期（ステップ数）
CK_COSINE_MIN    = 0.1   # 最小値係数（ck_base の何倍まで下げるか）
CK_COSINE_MAX    = 1.0   # 最大値係数
CK_FLOOR         = 0.02  # ck の絶対下限

# ── [改良B] クラスター動的再構築設定 ────────────────────────
CLUSTER_REBUILD_THRESHOLD = 0.5   # 精度改善がこの値(%)未満ならトリガー
CLUSTER_REBUILD_MIN_EPOCH = 20    # Epoch2以降から再構築を許可

# ============================================================
# [改良D] ピクセル選択方式フラグ
# ============================================================
PIXEL_SELECT_MODE = 'fisher'

# ============================================================
# [案1] Fisher空間分散制約パラメータ
# ============================================================
# スペックルサイズ ≈ 9px のとき min_dist=10 が推奨
# (128/10)^2 ≈ 163点 > 4クラス×30px=120点 なので収まる
# 補完発生が多い場合は min_dist を 7〜8 に下げるか
# NUM_PIXELS_PER_CLASS を 25 以下に減らすこと
FISHER_MIN_DIST = 10   # 選択済みピクセルとの最小距離 [px]

TASK_CLASS_NAMES = {
    'mnist':         [str(i) for i in range(10)],
    'fashion_mnist': ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                       'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'],
    'kmnist':        ['o', 'ki', 'su', 'tsu', 'na', 'ha', 'ma', 'ya', 're', 'wo'],
    'emnist':        [chr(ord('a') + i) for i in range(26)],
    'cifar10_gray':  ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck'],
}


def count_params(n_in, hidden, n_out):
    dims = [n_in] + hidden + [n_out]
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


def print_summary():
    n_in     = num_classes * NUM_PIXELS_PER_CLASS
    n_params = count_params(n_in, HIDDEN_DIMS, num_classes)
    print(f"mode={training_mode}  SLM={SLM_SIZE}  CCD={CCD_SIZE}  clusters={num_clusters}")
    print(f"pixels_per_class={NUM_PIXELS_PER_CLASS}  hidden_dims={HIDDEN_DIMS}  "
          f"output_lr={OUTPUT_LR}  dropout={DROPOUT_RATE}")
    print(f"DNN入力次元={n_in}  総パラメータ数={n_params}  "
          f"(MNISTの784次元に対して {n_in/784:.2f}倍)")
    print(f"[改良A] ckコサインアニーリング: cycle={CK_COSINE_CYCLE}  "
          f"min_coef={CK_COSINE_MIN}  floor={CK_FLOOR}")
    print(f"[改良B] クラスター動的再構築: threshold={CLUSTER_REBUILD_THRESHOLD}%  "
          f"min_epoch={CLUSTER_REBUILD_MIN_EPOCH}")
    print(f"[改良C] Dropout+BatchNorm: dropout_rate={DROPOUT_RATE}")
    print(f"[改良D] ピクセル選択方式: {PIXEL_SELECT_MODE}")
    print(f"[案1]   Fisher空間分散制約: FISHER_MIN_DIST={FISHER_MIN_DIST}px")
