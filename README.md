# murakami-research

研究内容ごとにディレクトリを分け、ライブラリはルート直下の共通仮想環境（uv）で一元管理する構成です。

## ディレクトリ構成

```
.
├── .venv/              # 共通の仮想環境（Git管理外）
├── pyproject.toml      # 共通ライブラリの依存関係定義
├── uv.lock             # 依存関係のロックファイル
├── c-SPSA/             # 光学的ニューラルネットワークのc-SPSA最適化
│   ├── script/         # 実行スクリプト
│   ├── modules_basic/  # 基本版のロジック（Googleスタイルdocstring）
│   ├── hashiguchi_modules/  # 先輩版のロジック
│   ├── docs/           # Sphinxドキュメント（docstringから自動生成）
│   ├── data/           # MNIST・実測透過行列（Git管理外）
│   ├── results/        # 実験結果（Git管理外）
│   └── notebooks/      # Jupyter notebook
└── BP/                 # 別テーマ用
```

## セットアップ（クローン後）

### 1. uv を入れる（未導入の場合）

```powershell
winget install --id astral-sh.uv -e
```

### 2. 依存関係を復元する

**PCの種類によってコマンドが変わります。**

| PC | コマンド | 使えるモード |
|---|---|---|
| 実機（SLM・カメラ・MATLABあり） | `uv sync --extra matlab` | 実機 + シミュレーション |
| その他（ノートPC等） | `uv sync` | シミュレーションのみ |

`pyproject.toml` と `uv.lock` から `.venv` が復元されます。

`matlabengine` は MATLAB 本体のローカルインストールが前提のため、オプション依存に
しています。MATLAB の無い PC で `--extra matlab` を付けるとインストールに失敗します。

### 3. 実機PCの場合のみ: MATLAB の場所を指定

`.m` ファイル群の場所が既定（`C:\Users\takab\Desktop\vscode_matlab`）と異なる場合、
環境変数で上書きできます。

```powershell
$env:CSPSA_MATLAB_DIR = "D:\path\to\vscode_matlab"
```

恒久的に設定するには、Windowsのシステム環境変数に登録してください。

### 4. 実行モードを選ぶ

`c-SPSA/modules_basic/config.py` の `MODE` を編集します。

```python
MODE = "sim"    # シミュレーション（PC単体で完結）
MODE = "real"   # 実機（SLM・カメラ・MATLABが必要）
```

## 実行

```powershell
cd c-SPSA
uv run python script\basic_cspsa.py
```

実行モード（実機 / シミュレーション）は `c-SPSA/modules_basic/config.py` の
`MODE` で切り替えます。詳細はドキュメントを参照してください。

## ドキュメント

コード中のdocstringからSphinxでHTMLを生成します。

```powershell
cd c-SPSA
uv run sphinx-build -b html docs docs/_build/html
```

生成された `docs/_build/html/index.html` をブラウザで開きます。
仕様を更新するときは、コード側のdocstringを編集してください。

## Git管理外のファイル

以下はサイズや再生成可能性の理由でリポジトリに含めていません。

| 対象 | 理由 | 復元方法 |
|---|---|---|
| `.venv/` | 環境依存・大容量 | `uv sync` |
| `*/data/MNIST/` | 実行時に自動ダウンロード | 自動 |
| `*/data/TM/` | **1ファイル1GB**（GitHubは100MB上限） | **要バックアップ** |
| `*/results/*/` | 実行のたびに増える生成物 | 再実行 |
| `*.pth` | 学習済み位相パターン | 再実行 |
| `docs/_build/` | docstringから再生成可能 | `sphinx-build` |

> **重要**: `c-SPSA/data/TM/` の実測透過行列（`real_TM_*.npy` /
> `imag_TM_*.npy`、計約2GB）は実験で測定した貴重なデータですが、
> サイズ制限のためGitでは管理できません。
> 外部ストレージ等に別途バックアップしてください。
> これらが無い場合、シミュレーションモードはランダムな透過行列で動作します。
