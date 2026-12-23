"""tests/lib と tests/src のテストをまとめて実行する。

使い方（リポジトリの根から）:
    uv run python c-SPSA/tests/run_tests.py

片方だけ実行する場合:
    uv run python -m unittest discover -s c-SPSA/tests/lib
    uv run python -m unittest discover -s c-SPSA/tests/src

tests/lib と tests/src には ``__init__.py`` を置かない。置くと、テストの
ディレクトリ名 ``lib`` が、本体のパッケージ ``scripts/lib`` と衝突する。
"""
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

suite = unittest.TestSuite()
for name in ("lib", "src"):
    start = TESTS_DIR / name
    suite.addTests(unittest.TestLoader().discover(str(start), top_level_dir=str(start)))

result = unittest.TextTestRunner(verbosity=1).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
