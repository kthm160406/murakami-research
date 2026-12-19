"""読み出し（MLP / 線形）とクラス数（4 / 10）を変えて、c-SPSA で random と lda_greedy を比べる。

条件：30画素、20エポック、テストデータ 850枚/クラス（MNIST テストの数字5が892枚のため）。
検証データは訓練データの各クラス末尾980枚（これまでと同じ）。

使い方: uv run python readout_classes.py <リポジトリの根> <クラス数 4|10> <mlp|linear> [試行 例 81-100] [mnist|fashion]

fashion を指定すると、MNIST の代わりに Fashion-MNIST を同じ前処理（Pad(2)→128×128→×π）で使う。
"""
import math
import sys
from pathlib import Path
root = Path(sys.argv[1]); n_classes = int(sys.argv[2]); readout = sys.argv[3]
trials = sys.argv[4] if len(sys.argv) > 4 else "81-100"
dataset_name = sys.argv[5] if len(sys.argv) > 5 else "mnist"
if dataset_name not in ("mnist", "fashion"):
    raise SystemExit(f"データセットは mnist か fashion: {dataset_name}")
sys.path.insert(0, str(root / "c-SPSA"))
sys.path.insert(0, str(root / "c-SPSA" / "scripts"))
from modules_basic import config
if readout not in ("mlp", "linear"):
    raise SystemExit(f"読み出しは mlp か linear: {readout}")
config.NUM_CLASSES = n_classes
config.PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS = 850
if readout == "linear":
    config.CLASSIFIER_HIDDEN_DIMS = ()      # 隠れ層なし：画素数→クラス数の線形層1枚
import compare_pixel_selection as c
from modules_basic.execution_log import run_with_log
from modules_basic.result_files import new_results_dir


def load_fashion_mnist():
    """Fashion-MNIST を load_mnist と同じ前処理で読む。"""
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Pad(2),
        transforms.Resize(config.SLM_SIZE),
        transforms.Lambda(lambda x: x * math.pi),
    ])
    train = datasets.FashionMNIST(str(config.DATA_DIR), train=True, transform=transform, download=True)
    test = datasets.FashionMNIST(str(config.DATA_DIR), train=False, transform=transform, download=True)
    return train, test


prefix = "pixel_selection_comparison"
if dataset_name == "fashion":
    c.load_mnist = load_fashion_mnist       # 比較スクリプトが読むデータを差し替える
    prefix += "_fashion"
args = c.parse_args(["--pixels", "30", "--methods", "random,lda_greedy", "--trials", trials,
                     "--track-validation"])
d = new_results_dir(f"{prefix}_{n_classes}class_{readout}")
print(f"[SETUP] データ {dataset_name}  クラス数 {config.NUM_CLASSES}  隠れ層 {config.CLASSIFIER_HIDDEN_DIMS}  "
      f"テスト {config.PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS}枚/クラス", flush=True)
raise SystemExit(run_with_log(lambda: c.main(args, d), d / "execution_log.txt"))
