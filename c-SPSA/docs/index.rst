c-SPSA 光学的ニューラルネットワーク
====================================

散乱媒質を透過する光を計算資源として用いる光学的ニューラルネットワークにおいて、
SLM（空間光変調器）に表示する位相パターンを **c-SPSA** で最適化し、
MNIST 手書き数字の分類が成立することを確認するコードのドキュメント。

このドキュメントは **コード中の docstring から自動生成** されている。
仕様を更新するときはコード側の docstring を編集すること。

.. toctree::
   :maxdepth: 2
   :caption: 目次

   overview
   api/index

ビルド方法
----------

.. code-block:: powershell

   cd C:\\Users\\takab\\Desktop\\murakami_vscode\\c-SPSA
   uv run sphinx-build -b html docs docs/_build/html

生成された ``docs/_build/html/index.html`` をブラウザで開く。

索引
----

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
