"""E0: EPOCHS=2 で compare_pixel_selection.py をひととおり動かす。"""
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "c-SPSA" / "scripts"))
sys.path.insert(0, str(root / "c-SPSA" / "scripts" / "src"))
from lib import config
config.PIXEL_JOINT_TP_EPOCHS = 2
import compare_pixel_selection as c
from lib.execution_log import run_with_log
from lib.result_files import new_results_dir
args = c.parse_args(["--pixels", "52", "--methods", "random,fisher_dist", "--trials", "41-42", "--track-validation"])
d = new_results_dir("pixel_selection_comparison_E0")
raise SystemExit(run_with_log(lambda: c.main(args, d), d / "execution_log.txt"))
