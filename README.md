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

## コマンド一覧

特記がない限り、以下のコマンドはすべて**リポジトリルート**から実行します。
実機固有のMATLABディレクトリを除き、パスはリポジトリルートからの相対パスです。

### セットアップ（クローン後）

#### 1. uv を入れる（未導入の場合）

```powershell
winget install --id astral-sh.uv -e
```

#### 2. 依存関係を復元する

**PCの種類によってコマンドが変わります。**

| PC | コマンド | 使えるモード |
|---|---|---|
| 実機（SLM・カメラ・MATLABあり） | `uv sync --extra matlab` | 実機 + シミュレーション |
| その他（ノートPC等） | `uv sync` | シミュレーションのみ |

`pyproject.toml` と `uv.lock` から `.venv` が復元されます。

`matlabengine` は MATLAB 本体のローカルインストールが前提のため、オプション依存に
しています。MATLAB の無い PC で `--extra matlab` を付けるとインストールに失敗します。

### 実行モードの選択

`c-SPSA/modules_basic/config.py` の `MODE` を編集します。

```python
MODE = "sim"    # シミュレーション（PC単体で完結）
MODE = "real"   # 実機（SLM・カメラ・MATLABが必要）
```

### シミュレーション実行

`MODE = "sim"` にしてから実行します。

通常学習でMLPへ入力するピクセルの合計数は
`c-SPSA/modules_basic/config.py` の `MLP_INPUT_PIXELS` で指定します。

```python
MLP_INPUT_PIXELS = 60
```

```powershell
uv run python c-SPSA\script\basic_cspsa.py
```

実行ごとの保存先`c-SPSA/results/<実行名>/`には`execution_log.txt`も作成されます。
ターミナルへ表示されるセットアップ、学習進捗、評価結果、保存先、警告を記録し、
途中で失敗した場合は例外トレースと終了コードも残します。

学習後には`class_intensity_distributions.png` / `.html`も保存されます。最終TPへ
テストMNIST位相を加えて得た正規化後CCD強度をクラス別に平均し、MLP入力として
選択されたピクセル位置を重ねて表示します。テスト推論時の強度を再利用するため、
実機でも可視化のための追加撮影は行いません。

### 学習後のMLP入力ピクセル数最適化

`basic_cspsa.py` が保存した学習済みSLM位相を固定し、MLPへ渡すピクセル数を
Optuna TPEで探索します。引数を省略すると、必要なチェックポイントが揃った最新の
sim実行結果を使います。この処理はTMを使うsimモード専用で、realモードでは
実行できません。

```powershell
uv run python c-SPSA\script\optimize_pixels.py
```

任意の実行結果を指定する場合：

```powershell
uv run python c-SPSA\script\optimize_pixels.py c-SPSA\results\<実行名>
```

富岡博士論文5.2節の要領に合わせ、カメラ全画素からMLPへ接続する入力ノード数
`N_in` を探索します。探索範囲、試行数、目標精度、マスクの乱数シード、MLP学習条件、
ペナルティ、使用データ枚数は、すべて `c-SPSA/modules_basic/config.py` の
`PIXEL_SEARCH_*` で始まる設定値から変更できます。

候補数ごとに入力次元が変わるため、保存済みSLM位相は固定したままMLPだけを
学習し直します。論文5.2節では候補ごとに光学層と電子層をend-to-end再学習しますが、
この基本版では「学習済みモデルに対する後段最適化」とするため位相を固定しています。
探索用の学習・検証データはMNIST公式訓練データから重複なく取得します。TPEが
推奨ピクセル数を決定した後、探索中に一度も参照していないMNIST公式テストデータで
MLPを最終評価し、複数マスクシードに対するテスト精度の平均と標準偏差を表示します。
最終テスト枚数は`PIXEL_SEARCH_TEST_SIZE_PER_CLASS`で設定できます。
最適化は `basic_cspsa.py` から自動実行されず、上記コマンドを明示的に実行した場合だけ
開始されます。ファイルへの探索結果保存は行わず、最後に最終テスト精度と
推奨ピクセル数をターミナルへ表示します。

### 実機実行

実機PCでは、まずMATLABを含む依存関係を導入します。

```powershell
uv sync --extra matlab
```

MATLABの `.m` ファイル群の場所が既定
（`C:\Users\takab\Desktop\vscode_matlab`）と異なる場合は、実機固有の絶対パスを
環境変数で指定します。

```powershell
$env:CSPSA_MATLAB_DIR = "D:\path\to\vscode_matlab"
```

恒久的に設定するには、Windowsのシステム環境変数に登録してください。

`MODE = "real"` にしてから実行します。

```powershell
uv run python c-SPSA\script\basic_cspsa.py
```

### 保存済み位相パターンの確認

最新の `W_phase_final.pth` を自動的に探して表示・可視化します。

```powershell
uv run python c-SPSA\script\inspect_phase.py
```

任意の結果を指定する場合：

```powershell
uv run python c-SPSA\script\inspect_phase.py c-SPSA\results\<実行名>\W_phase_final.pth
```

### Sphinxドキュメントの生成

コード中のdocstringからSphinxでHTMLを生成します。

```powershell
uv run sphinx-build -b html c-SPSA\docs c-SPSA\docs\_build\html
```

生成したドキュメントを既定のブラウザで開く場合：

```powershell
start c-SPSA\docs\_build\html\index.html
```

生成先は `c-SPSA/docs/_build/html/index.html` です。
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
