"""ピクセル最適化ログを自動読取し、保存済みTPをsimで固定評価する。

引数で指定した``pixel_optimization_...``の``execution_log.txt``から、TP取得元、
推奨ピクセル数、推奨座標を読み取る。``MODE``はsimへ自動設定する。TPは更新せず、
選択座標の強度を使ってMLPだけを再学習し、未使用テストデータで最終評価する。
"""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from modules_basic import config
from evaluate_real import parse_args, run_with_log


if __name__ == "__main__":
    config.MODE = "sim"
    prefix = "sim_fixed_phase_evaluation"
    raise SystemExit(
        run_with_log(
            parse_args(__doc__),
            required_mode=None,
            result_prefix=prefix,
            command_name="evaluate_fixed_phase.py",
        )
    )
