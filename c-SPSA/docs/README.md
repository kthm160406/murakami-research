# ドキュメント

このドキュメントは **コード中の Google スタイル docstring から自動生成** される。
仕様を更新するときは `.md` や `.rst` ではなく、**コード側の docstring を編集** すること。

## ビルド

ビルドと表示に使うコマンドは、プロジェクトルートの
[`README.md`](../../README.md#sphinxドキュメントの生成) にまとめてある。
すべてリポジトリルートから相対パスで実行する。

生成先は `c-SPSA/docs/_build/html/index.html`。
VS Code では、エクスプローラで `index.html` を右クリックして
「Open with Live Server」でも開ける。

## 構成

| ファイル | 役割 |
|---|---|
| `conf.py` | Sphinx の設定（テーマ・拡張機能・napoleon 設定） |
| `index.rst` | トップページ |
| `overview.rst` | 概要（`scripts/lib` パッケージの docstring を取り込む） |
| `history.md` | 研究の経緯（BO による座標探索 → 初期TPへの依存 → 初期TPに基づく選択）と結果の置き場所。Sphinx には含めない |
| `api/*.rst` | モジュールごとの API ページ（中身は自動生成） |
| `_build/` | 生成物（コミット不要） |

`api/*.rst` は `automodule` ディレクティブを書いているだけで、
内容はすべてコードの docstring から来る。
**モジュールを追加した場合のみ** `api/` に対応する `.rst` を1つ足し、
`api/index.rst` の toctree に名前を追記する。

## docstring の書き方

Google スタイルを使う。`sphinx.ext.napoleon` が解釈する。

```python
def example(arg1, arg2=None):
    """1行で要約を書く。

    詳細な説明をここに書く。複数段落でもよい。

    Args:
        arg1 (int): 引数の説明。
        arg2 (str, optional): 省略可能な引数。

    Returns:
        bool: 戻り値の説明。

    Raises:
        ValueError: どういうときに送出されるか。

    Note:
        補足事項。設計の理由などはここに書く。

    Warning:
        注意が必要な挙動。
    """
```

### 日本語で書くときの注意

reStructuredText はインライン記法の直後に **全角文字** が来るとエラーになる。
バックスラッシュ + 空白でエスケープする。

```rst
NG:  ``code``（説明）
OK:  ``code``\ （説明）
```

Python の docstring 内では `\\ ` のように書く（raw 文字列 `r"""..."""` なら `\ `）。

### 表を書くとき

桁揃えが必要な simple table は壊れやすいので `list-table` を使う。

```rst
.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 項目
     - 説明
   * - foo
     - foo の説明
```

### 数式

```rst
インライン: :math:`a_k = A_0 / (A+k)^\alpha`

ブロック:

.. math::

    W_{k+1} = W_k + v_{k+1}
```

バックスラッシュを使うので、docstring は raw 文字列 (`r"""..."""`) にすること。
