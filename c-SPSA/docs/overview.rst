概要
====

パッケージ全体の設計思想・アルゴリズム・処理の流れは、
:mod:`modules_basic` パッケージの docstring にまとめてある。

.. automodule:: modules_basic
   :no-members:

実行スクリプト
--------------

``script/`` 以下に2つの実行スクリプトがある。

``script/basic_cspsa.py``
    学習から評価・結果保存までを通して実行するエントリポイント。

    .. code-block:: powershell

       uv run python script\\basic_cspsa.py

``script/inspect_phase.py``
    保存済みの位相パターン (``.pth``) を読み込んで内容を表示・可視化する。
    引数を省略すると ``results/`` 内で最も新しい実行結果を自動で探す。

    .. code-block:: powershell

       uv run python script\\inspect_phase.py
       uv run python script\\inspect_phase.py results\\<実行名>\\W_phase_final.pth

実行モードの切り替え
--------------------

:data:`modules_basic.config.MODE` を書き換える。

============ ================================ ==========================
値           光学系の実体                     MATLAB
============ ================================ ==========================
``"sim"``    透過行列との行列積               不要
``"real"``   SLM・カメラ実機                  必要
============ ================================ ==========================

``"real"`` では MATLAB 本体に加えて ``matlabengine`` パッケージ、
および ``matlab_init.m`` などの ``.m`` ファイルが必要になる。
詳細は :mod:`modules_basic.optics` を参照。
