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

`c-SPSA/modules_basic/config.py`の`MODE`を既定値として使用します。

```python
MODE = "sim"    # シミュレーション（PC単体で完結）
MODE = "real"   # 実機（SLM・カメラ・MATLABが必要）
```

`basic_cspsa.py`では`--mode sim`または`--mode real`を指定すると、config.pyを
編集せず、その実行だけモードを上書きできます。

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

ログ冒頭の`[REPRODUCE]`には、実際の処理と対応するコマンド・主要config・TPの
扱いをまとめて記録します。例えば通常学習では次の形式になります。

```text
[REPRODUCE] 実行コマンド:
            uv run python c-SPSA\script\basic_cspsa.py
[REPRODUCE] 対応する主要config:
            MODE = "sim"
            MLP_INPUT_PIXELS = 26
            MLP_PIXEL_INDICES = (442, 483, ...)
[REPRODUCE] TP: ランダム初期化し、c-SPSAで更新（固定しない）
[REPRODUCE] MLP: ランダム初期化し、Adamで更新
```

`evaluate_fixed_phase.py`と`evaluate_real.py`のログでは、それぞれの実行コマンド、
同じ3設定、固定TPの取得元、MLPを再学習したことが記録されます。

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

入力数をTPEで決定した後、その数を固定してCCD座標も探索します。最初に全CCDから
ランダムマスクを評価し、高精度マスクでの出現頻度と通常学習時の選択座標から候補を
絞ります。候補内ではBayesianRidge代理モデルが未評価マスクの検証精度と不確実性を
予測し、UCB獲得関数で次のマスクを逐次提案します。座標探索の試行数などは
`PIXEL_COORD_*`で設定できます。代理モデルは探索専用で、MNIST分類自体は各マスクに
対して再学習するMLPが行います。

候補数ごとに入力次元が変わるため、保存済みSLM位相は固定したままMLPだけを
学習し直します。論文5.2節では候補ごとに光学層と電子層をend-to-end再学習しますが、
この基本版では「学習済みモデルに対する後段最適化」とするため位相を固定しています。
探索用の学習・検証データはMNIST公式訓練データから重複なく取得します。TPEが
推奨ピクセル数を決定した後、探索中に一度も参照していないMNIST公式テストデータで
MLPを最終評価し、複数マスクシードに対するテスト精度の平均と標準偏差を表示します。
最終テスト枚数は`PIXEL_SEARCH_TEST_SIZE_PER_CLASS`で設定できます。
最適化は `basic_cspsa.py` から自動実行されず、上記コマンドを明示的に実行した場合だけ
開始されます。実行フローは次のとおりです。

1. 引数で指定したsim結果、または必要ファイルが揃った最新sim結果を選択
2. 学習済みTPを固定し、TMから学習・検証・最終テスト用CCD強度を取得
3. TPEで目標精度を満たす最小入力ピクセル数を探索
4. 高精度ランダムマスクの頻度から候補座標を絞り込み
5. BayesianRidge代理モデルとUCBで固定数の座標を探索
6. 探索に使っていないMNIST公式テストデータで最終評価
7. 推奨値とconfig.pyへの設定方法を保存

実行するたびに、次の専用ディレクトリを新規作成します。

```text
c-SPSA/results/pixel_optimization_Nslm128_Nccd128_<日時>/
├── execution_log.txt
└── recommended_config.txt
```

`execution_log.txt`にはTPE、座標探索、各MLP評価時間、最終精度、警告、例外、
実行時間と終了コードを含む全ターミナル出力をUTF-8で保存します。
`recommended_config.txt`には使用した学習結果、推奨ピクセル数・座標、最終精度、
`config.py`へ設定する値、通常学習コマンドと注意事項を保存します。

通常学習で最適化済み座標を使う場合は、表示された値を設定します。

```python
MLP_INPUT_PIXELS = 26
MLP_PIXEL_INDICES = (12, 345, 678, ...)  # 要素数をMLP_INPUT_PIXELSと一致させる
```

ランダム選択へ戻す場合は`MLP_PIXEL_INDICES = None`とします。

既定の座標探索では、頻度事前64マスク、BO初期24マスク、BO逐次提案40マスク、
最終評価3シードの合計131回MLPを学習します。現在の数探索
（`PIXEL_SEARCH_TRIALS=200`、3マスク/試行）の600回に対して約21.8%の追加です。
26入力・CPUでの小規模実測では、特徴取得後の座標探索は約1.5～10分、通常は
2～5分が目安です。early stoppingまでのepoch数とデバイスで変動し、各マスクと
座標探索全体の実測時間は`[COORD]`ログに表示されます。短縮する場合は
`PIXEL_COORD_FREQUENCY_MASKS`、`PIXEL_COORD_BO_INITIAL_MASKS`、
`PIXEL_COORD_BO_TRIALS`を減らします。

### 保存済みTP・最適化済み座標のsim固定評価

通常の`basic_cspsa.py`は毎回TPをランダム初期化してc-SPSA学習します。保存済み
TPと最適化済みCCD座標を固定したまま動作確認する場合は、別スクリプトを使います。
この処理ではTPを更新せず、指定TMから取得した強度でMLPだけを再学習します。

ピクセル最適化結果ディレクトリを引数に渡します。その中の`execution_log.txt`から
元のsim実行結果、`MLP_INPUT_PIXELS`、`MLP_PIXEL_INDICES`を自動的に読み取ります。
`MODE`も`"sim"`へ自動設定されるため、これらをconfig.pyへ手入力する必要はありません。

```powershell
uv run python c-SPSA\script\evaluate_fixed_phase.py c-SPSA\results\<pixel_optimization実行名>
```

現在の例では次のコマンドです。

```powershell
uv run python c-SPSA\script\evaluate_fixed_phase.py c-SPSA\results\pixel_optimization_Nslm128_Nccd128_20260829_163526_025116
```

学習・検証・テスト画像数、特徴取得バッチサイズ、MLP最大epoch、early stopping、
MLPバッチサイズ、乱数シードには、実機固定評価と共通の`REAL_EVAL_*`設定を使います。
出力は次の専用ディレクトリに保存されます。

```text
c-SPSA/results/sim_fixed_phase_evaluation_Nslm128_Nccd128_<日時>/
├── execution_log.txt
├── evaluation_summary.txt
├── W_phase_fixed.pth
├── classifier_sim_final.pth
├── selected_pixels.png / .html
├── class_intensity_distributions.png / .html
└── confusion_matrix.png / .html
```

### 最適化ログの自動読取とTP更新モードの対応

`pixel_optimization_.../execution_log.txt`から入力ピクセル数・座標・最適化元を
自動識別できます。以下の4コマンドでは`MODE`、`MLP_INPUT_PIXELS`、
`MLP_PIXEL_INDICES`の手入力は不要です。

| 光学系 | TP | コマンド |
|---|---|---|
| sim | 新規初期化して更新 | `basic_cspsa.py --mode sim --pixel-optimization-results <最適化結果>` |
| real | 新規初期化して更新 | `basic_cspsa.py --mode real --pixel-optimization-results <最適化結果>` |
| sim | 保存済みTPを固定 | `evaluate_fixed_phase.py <最適化結果>` |
| real | 保存済みTPを固定 | `evaluate_real.py <最適化結果>` |

現在の最適化結果を使い、simでTPを固定せず再学習する例：

```powershell
uv run python c-SPSA\script\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\pixel_optimization_Nslm128_Nccd128_20260829_163526_025116
```

実機でTPを固定せず再学習する場合は、上記の`--mode sim`を`--mode real`へ
変更します。どのコマンドでも、実際に自動設定された値とTPの扱いが
`execution_log.txt`冒頭の`[REPRODUCE]`へ記録されます。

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

### 最適化済み座標と保存済みTPの実機評価

座標最適化に使用したsim実行結果のTPを固定して実機SLMへ表示し、最適化済み
CCD座標の実機強度でMLPだけを再学習・評価します。`basic_cspsa.py`とは独立した
処理であり、TPへのc-SPSA更新は行いません。

MLP学習用・検証用・最終テスト用の画像数、撮影バッチサイズ、MLP最大epoch、
early stopping、MLPバッチサイズ、乱数シードは同ファイルの`REAL_EVAL_*`で
設定できます。学習用と検証用には互いに重複しないMNIST公式訓練画像を使い、
全てのモデル選択後にMNIST公式テスト画像で最終評価します。

ピクセル最適化結果ディレクトリを引数に渡します。`execution_log.txt`から元TP、
入力数、座標を自動的に読み取り、`MODE`も`"real"`へ自動設定します。

```powershell
uv run python c-SPSA\script\evaluate_real.py c-SPSA\results\<pixel_optimization実行名>
```

実行するたびに、次の専用ディレクトリを新規作成します。

```text
c-SPSA/results/real_evaluation_Nslm128_Nccd128_<日時>/
├── execution_log.txt
├── evaluation_summary.txt
├── W_phase_fixed.pth
├── classifier_real_final.pth
├── selected_pixels.png / .html
├── class_intensity_distributions.png / .html
└── confusion_matrix.png / .html
```

`execution_log.txt`には実機撮影、MLP学習、評価、例外、実行時間を記録します。
`evaluation_summary.txt`にはTP取得元、固定座標、データ数、検証精度、最終テスト
精度を記録します。TM測定時と実機評価時でCCDのROI・向き・flatten順序、散乱媒質、
光学配置が一致していることを事前に確認してください。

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
