"""random と lda_greedy を80エポック学習し、差が縮み切るかを確かめる（試行81〜90）。"""
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "c-SPSA"))
sys.path.insert(0, str(root / "c-SPSA" / "scripts"))
from modules_basic import config
config.PIXEL_JOINT_TP_EPOCHS = 80
import compare_pixel_selection as c
from modules_basic.execution_log import run_with_log
from modules_basic.result_files import new_results_dir
args = c.parse_args(["--pixels", "52", "--methods", "random,lda_greedy", "--trials", "81-90", "--track-validation"])
d = new_results_dir("pixel_selection_comparison_80epochs")
raise SystemExit(run_with_log(lambda: c.main(args, d), d / "execution_log.txt"))
