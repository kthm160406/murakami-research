"""Sphinx の設定。

ドキュメントはコード中の Google スタイル docstring から自動生成する。
ビルドと表示に使うコマンドはプロジェクトルートの README.md にまとめてある。
"""
import sys
from pathlib import Path

# scripts/lib を import できるようにする（autodoc が実際に import するため）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

# ============================================================
# プロジェクト情報
# ============================================================
project = "c-SPSA 光学的ニューラルネットワーク"
author = "murakami"
copyright = "2026, murakami"
release = "0.1.0"

# ============================================================
# 拡張機能
# ============================================================
extensions = [
    "sphinx.ext.autodoc",      # docstring から API ドキュメントを生成
    "sphinx.ext.napoleon",     # Google スタイル docstring を解釈
    "sphinx.ext.viewcode",     # 各項目に対応するソースコードへのリンクを付ける
    "sphinx.ext.intersphinx",  # 外部ライブラリのドキュメントへリンク
    "sphinx.ext.mathjax",      # 数式を表示
    "sphinx.ext.todo",
]

# ============================================================
# napoleon（Google スタイル docstring の解釈設定）
# ============================================================
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = True   # _capture_real などの内部実装も出す
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_examples = True
napoleon_use_rtype = False                 # 戻り値の型を説明文と同じ行に出す
napoleon_use_ivar = True                   # Attributes をフィールド一覧で出し、dataclass の属性と二重に載らないようにする

# ============================================================
# autodoc
# ============================================================
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",   # ソース中の並び順を保つ
    "undoc-members": False,
    "private-members": True,      # _start_matlab などを含める
    "show-inheritance": True,
}
autodoc_typehints = "description"

# torch などの重いパッケージは import せずにモック化する選択肢もあるが、
# 本プロジェクトでは実際に import できる前提とする（型情報が正確になる）。
autodoc_mock_imports = ["matlab"]  # MATLAB Engine は環境依存なのでモック

# ============================================================
# intersphinx（外部ドキュメントへのリンク）
# ============================================================
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}

# ============================================================
# 一般設定
# ============================================================
language = "ja"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]
todo_include_todos = True

# ============================================================
# HTML 出力
# ============================================================
html_theme = "furo"
html_static_path = []
html_title = f"{project} v{release}"
