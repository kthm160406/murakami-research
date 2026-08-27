"""保存済みの位相パターン(.pth)を読み込み、内容を表示・可視化する単体スクリプト。

.pth はPyTorchのテンソルをpickle形式で保存したバイナリファイルなので、
中身をテキストで要約し、虹色版・白黒版のヒートマップ画像として出力する。
（要約・可視化の本体は modules_basic/inspection.py にある）

引数を省略した場合は results/ 内で最も新しい実行ディレクトリの
W_phase_final.pth を自動で探す。生成した図は、読み込んだ .pth と同じ
ディレクトリに保存する。

使い方:
    python script\\inspect_phase.py
        最新の実行結果の W_phase_final.pth を見る
    python script\\inspect_phase.py results\\sim_..._20260724_163045\\W_phase_final.pth
        任意のファイルを指定する
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from modules_basic import config, inspection

TARGET_NAME = "W_phase_final.pth"


def resolve_path():
    """引数、または最新の実行ディレクトリから対象の .pth を決める。"""
    if len(sys.argv) > 1:
        return Path(sys.argv[1])

    latest = config.find_latest_run_dir(filename=TARGET_NAME)
    if latest is None:
        print(f"[ERROR] {config.RESULTS_ROOT} に {TARGET_NAME} を含む実行結果が見つかりません")
        sys.exit(1)

    print(f"[INFO] 最新の実行結果を使用します: {latest.name}")
    return latest / TARGET_NAME


def main():
    path = resolve_path()

    if not path.exists():
        print(f"[ERROR] ファイルが見つかりません: {path}")
        sys.exit(1)

    # 図は読み込んだ .pth と同じディレクトリに出力する
    config.RESULTS_DIR = path.parent

    phase = inspection.load_phase(path)
    inspection.report_phase(phase, name=path.stem, source=path)


if __name__ == "__main__":
    main()
