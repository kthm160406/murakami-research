"""実行中の標準出力と標準エラーをターミナルとログへ同時に書き出す。"""

from __future__ import annotations

import sys
import threading
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from pprint import pformat


class _TeeStream:
    """1つのテキストストリームへの書き込みを2つの出力先へ複製する。"""

    def __init__(self, terminal, log_file, lock):
        self.terminal = terminal
        self.log_file = log_file
        self.lock = lock

    def write(self, text):
        """ターミナルとログファイルへ同じ文字列を書き込む。"""
        with self.lock:
            self.terminal.write(text)
            self.log_file.write(text)
        return len(text)

    def flush(self):
        """両方の出力先をフラッシュする。"""
        with self.lock:
            self.terminal.flush()
            self.log_file.flush()

    def isatty(self):
        """進捗表示が従来どおり端末を判定できるようにする。"""
        return self.terminal.isatty()

    @property
    def encoding(self):
        """元のターミナルと同じ文字エンコーディングを公開する。"""
        return self.terminal.encoding

    def fileno(self):
        """端末ファイル記述子を必要とするライブラリへ委譲する。"""
        return self.terminal.fileno()


@contextmanager
def tee_console_output(log_path, append=False):
    """標準出力・標準エラーを端末へ表示しながらUTF-8ログへ保存する。

    Args:
        log_path (pathlib.Path): 作成するログファイルのパス。
        append (bool): ``True`` なら既存のログの後ろへ書き足す（探索の再開用）。

    Yields:
        pathlib.Path: 絶対パスへ変換したログファイルのパス。
    """
    log_path = Path(log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    lock = threading.RLock()

    mode = "a" if append else "w"
    with log_path.open(mode, encoding="utf-8", buffering=1) as log_file:
        sys.stdout = _TeeStream(original_stdout, log_file, lock)
        sys.stderr = _TeeStream(original_stderr, log_file, lock)
        try:
            yield log_path
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr


def print_reproduction_block(command, config_values, notes=None):
    """実行コマンドと対応する主要config値をコピー可能な形で表示する。

    ``tee_console_output``の内側で呼ぶと、ターミナル表示と同じ内容が
    ``execution_log.txt``にも残る。長い座標タプルは複数行へ整形する。

    Args:
        command (str): リポジトリルートから実行する再現用コマンド。
        config_values (dict): 設定名から実行時の値への対応。
        notes (list[str], optional): TPの扱いなど、config以外の再現条件。
    """
    print("[REPRODUCE] 実行コマンド:")
    print(f"            {command}")
    print("[REPRODUCE] 対応する主要config:")
    for name, value in config_values.items():
        if isinstance(value, str):
            rendered = f'"{value}"'
        else:
            rendered = pformat(value, width=96, compact=True, sort_dicts=False)
        lines = rendered.splitlines() or [rendered]
        print(f"            {name} = {lines[0]}")
        continuation_indent = " " * (12 + len(name) + 3)
        for line in lines[1:]:
            print(f"{continuation_indent}{line}")
    for note in notes or []:
        print(f"[REPRODUCE] {note}")


def run_with_log(main, log_path, append=False):
    """``main()`` を実行し、端末出力・開始/終了時刻・例外をログへ残す。

    Args:
        main (callable): 引数なしで呼ぶ処理本体。
        log_path (pathlib.Path): ログファイル。
        append (bool): ``True`` なら既存のログへ書き足す（再開用）。

    Returns:
        int: 終了コード。正常終了0、中断130、例外1。
    """
    exit_code = 0
    with tee_console_output(log_path, append=append) as resolved_log_path:
        started_at = datetime.now().astimezone()
        print(f"[LOG] 実行ログ: {resolved_log_path}")
        print(f"[LOG] 開始時刻: {started_at.isoformat(timespec='seconds')}")
        try:
            main()
        except KeyboardInterrupt:
            exit_code = 130
            print("\n[ERROR] ユーザー操作により中断されました", file=sys.stderr)
            traceback.print_exc()
        except BaseException:
            exit_code = 1
            print("\n[ERROR] 例外が発生しました", file=sys.stderr)
            traceback.print_exc()
        finally:
            finished_at = datetime.now().astimezone()
            elapsed = (finished_at - started_at).total_seconds()
            print(f"[LOG] 終了時刻: {finished_at.isoformat(timespec='seconds')}")
            print(f"[LOG] 実行時間: {elapsed:.1f}秒 / 終了コード: {exit_code}")
    return exit_code
