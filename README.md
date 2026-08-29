# murakami-research

光学ニューラルネットワークのc-SPSA学習、MLP入力ピクセル最適化、実機評価を行う
研究用リポジトリです。依存関係はルート直下のuv環境で管理します。

以下のコマンドは、特記がない限りすべてリポジトリルートから実行してください。

## セットアップ

uvが未導入の場合：

```powershell
winget install --id astral-sh.uv -e
```

依存関係を復元します。

| 実行環境 | コマンド |
|---|---|
| simのみ | `uv sync` |
| SLM・カメラ・MATLAB実機 | `uv sync --extra matlab` |

MATLAB本体がないPCでは`--extra matlab`を付けないでください。

## 主なディレクトリ

```text
.
├── pyproject.toml          # 依存関係
├── uv.lock                 # バージョン固定
├── c-SPSA/
│   ├── modules_basic/      # 基本版の実装とconfig.py
│   ├── scripts/            # 現行処理の実行スクリプト
│   ├── legacy/             # 橋口版の参照実装（現行処理から独立）
│   ├── docs/               # Sphinxドキュメント
│   ├── notebooks/          # 分析・検証用Notebook
│   ├── data/MNIST/         # 自動取得、Git管理外
│   ├── data/TM/            # 実測TM、Git管理外
│   └── results/            # 実行結果、Git管理外
├── BP/
└── ch5_architecture_search/ # 参照実装、Git管理外
```

## config.py

主な実験条件は`c-SPSA/modules_basic/config.py`で設定します。

| 設定 | 意味 |
|---|---|
| `SLM_SIZE`, `CCD_SIZE` | SLM・CCDの一辺の画素数 |
| `NUM_CLASSES` | 使用するMNISTクラス数（0から順番） |
| `TRAIN_SIZE_PER_CLASS` | 1エポック・1クラスあたりの訓練枚数 |
| `TEST_SIZE_PER_CLASS` | 1クラスあたりのテスト枚数 |
| `BATCH_SIZE`, `EPOCHS` | 通常学習のバッチサイズ・エポック数 |
| `NUM_CLUSTERS` | c-SPSAでSLMを分割するクラスタ数 |
| `INITIAL_PHASE_SEED` | 初期TPを再現するシード |
| `CLUSTER_KMEANS_SEED` | クラスタ分割を再現するシード |
| `MLP_INPUT_PIXELS` | MLPへ入力するCCDピクセル数 |
| `MLP_PIXEL_INDICES` | 固定座標。`None`ならランダム |
| `CLASSIFIER_*` | MLP構造、Dropout、学習率 |

`basic_cspsa.py`の`--mode`と`--pixel-optimization-results`を使うと、`MODE`、
入力数、座標、MLP構成をその実行だけ自動設定できます。config.py自体は書き換えません。

## 最初から実行する手順

以下はすべてリポジトリルートで実行します。`<sim学習結果>`と`<最適化結果>`は、
実行時に表示される`c-SPSA/results/`内のディレクトリ名へ置き換えてください。

### sim：学習・最適化・比較

1. 環境を準備します。

   ```powershell
   uv sync
   ```

2. `config.py`で実験条件を設定します。少なくとも`SLM_SIZE`、`CCD_SIZE`、
   `NUM_CLASSES`、データ枚数、`EPOCHS`、`NUM_CLUSTERS`を確認し、最適化座標を
   まだ使わない最初の学習では`MLP_PIXEL_INDICES = None`にします。
   `INITIAL_PHASE_SEED`と`CLUSTER_KMEANS_SEED`は、後の比較が終わるまで変更しません。
   実測TMを使う場合は、対応する2ファイルを`c-SPSA/data/TM/`へ配置します。

3. 最適化元となるモデルを学習・テストします。

   ```powershell
   uv run python c-SPSA\scripts\basic_cspsa.py --mode sim
   ```

   TPとMLPを新規学習し、`sim_Nslm...`結果ディレクトリを作成します。
   ログに表示される初期TPシードとクラスタ分割IDも記録されます。

4. 手順3の学習済みTPを使い、MLP入力ピクセル数と座標を最適化します。

   ```powershell
   uv run python c-SPSA\scripts\optimize_pixels.py c-SPSA\results\<sim学習結果>
   ```

   `pixel_optimization_Nslm...`結果ディレクトリに、推奨ピクセル数、座標、ログ、
   再学習コマンドが保存されます。この最適化はsim専用です。

5. 推奨座標を使い、TPとMLPを最初から再学習します。

   ```powershell
   uv run python c-SPSA\scripts\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\<最適化結果>
   ```

6. 同じ入力数・MLP構成、同じ初期TP・クラスタ分割で、座標だけをランダムにして
   比較実験を行います。

   ```powershell
   uv run python c-SPSA\scripts\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\<最適化結果> --random-pixel-coordinates
   ```

7. 手順5と6の`execution_log.txt`で、`クラスタ分割ID`が同一であることを確認してから
   テスト精度を比較します。IDが異なる場合は`INITIAL_PHASE_SEED`、
   `CLUSTER_KMEANS_SEED`、`NUM_CLUSTERS`が両実行で同じか確認してください。

### real：実機で新規学習・比較

1. MATLAB実機用の依存関係を準備し、MATLAB Engineを確認します。

   ```powershell
   uv sync --extra matlab
   uv run python -c "import matlab.engine; print('MATLAB Engine OK')"
   ```

2. MATLAB連携ファイルのディレクトリを設定します。

   ```powershell
   $env:CSPSA_MATLAB_DIR = "D:\path\to\vscode_matlab"
   ```

   このディレクトリには`matlab_init.m`と`slm_camera_sync_realimag_phase4.m`が必要です。
   MATLAB側の`save_dir`、SLM番号、露光、ゲイン、カメラROIも実機に合わせます。

3. `config.py`の`SLM_SIZE`、`CCD_SIZE`、`NUM_CLASSES`、データ枚数、`EPOCHS`を確認します。
   simの最適化結果を使う場合、SLM・CCDサイズとクラス数は最適化元と一致させます。
   最初はデータ枚数と`EPOCHS`を小さくして、SLM表示と撮影経路を確認してください。

4. simで得た推奨座標を使う場合は、次のコマンドで実機上のTPとMLPを新規学習します。

   ```powershell
   uv run python c-SPSA\scripts\basic_cspsa.py --mode real --pixel-optimization-results c-SPSA\results\<最適化結果>
   ```

   simのTPを固定して転用する処理ではありません。実機測定に基づいてTPをc-SPSA、
   MLPをAdamで最初から学習します。simで最適化した座標は、実機との光学差により
   必ずしも実機で最適とは限りません。

5. 実機でも座標だけをランダムにした比較を行う場合は、同じ最適化結果へ
   `--random-pixel-coordinates`を追加します。

   ```powershell
   uv run python c-SPSA\scripts\basic_cspsa.py --mode real --pixel-optimization-results c-SPSA\results\<最適化結果> --random-pixel-coordinates
   ```

   最適化座標の実行とクラスタ分割IDが一致していることを確認してから精度を比較します。

6. 最適化結果を使わず、config.pyのピクセル数・座標設定で実機学習する場合は
   次を実行します。

   ```powershell
   uv run python c-SPSA\scripts\basic_cspsa.py --mode real
   ```

## コマンド早見表

`<最適化結果>`は`c-SPSA/results/pixel_optimization_...`ディレクトリです。

| 光学系 | TP | CCD座標 | コマンド |
|---|---|---|---|
| sim | 新規学習 | config | `basic_cspsa.py --mode sim` |
| real | 新規学習 | config | `basic_cspsa.py --mode real` |
| sim | 新規学習 | 最適化座標 | `basic_cspsa.py --mode sim --pixel-optimization-results <最適化結果>` |
| real | 新規学習 | 最適化座標 | `basic_cspsa.py --mode real --pixel-optimization-results <最適化結果>` |
| sim | 新規学習 | 同数のランダム座標 | 上のsimコマンドに`--random-pixel-coordinates`を追加 |
| real | 新規学習 | 同数のランダム座標 | 上のrealコマンドに`--random-pixel-coordinates`を追加 |

実際には各スクリプト名の前へ次を付けます。

```powershell
uv run python c-SPSA\scripts\<スクリプト名と引数>
```

## 通常学習：basic_cspsa.py

simでconfigの座標設定を使う場合：

```powershell
uv run python c-SPSA\scripts\basic_cspsa.py --mode sim
```

- `MLP_PIXEL_INDICES = None`：`MLP_INPUT_PIXELS`個をランダム選択
- `MLP_PIXEL_INDICES = (...)`：指定座標を使用
- TPは毎回初期化し、c-SPSAで更新
- MLPはAdamで同時学習

結果は`c-SPSA/results/<mode>_Nslm..._<日時>/`へ保存されます。主な出力は
`execution_log.txt`、`W_phase_final.pth`、`classifier_final.pth`、学習曲線、
混同行列、選択画素、クラス別CCD平均強度です。

`class_intensity_distributions.html`では各画素にカーソルを合わせると、CCD座標と
正規化後のクラス平均強度を確認できます。PNGは静止画です。

## 学習後のピクセル数・座標最適化：optimize_pixels.py

この処理はsim専用です。`config.MODE = "sim"`にして、先に`basic_cspsa.py`で
`W_phase_final.pth`と`classifier_final.pth`を作成してください。

最新のsim結果を使う場合：

```powershell
uv run python c-SPSA\scripts\optimize_pixels.py
```

元のsim結果を明示する場合：

```powershell
uv run python c-SPSA\scripts\optimize_pixels.py c-SPSA\results\<sim実行名>
```

### 処理フロー

1. 学習済みTPとTMから学習・検証・最終テスト特徴を取得
2. Optuna TPEで目標精度を満たす最小入力数`N_in`を探索
3. `N_in`を固定し、ランダムマスクの精度寄与から候補座標を作成
4. BayesianRidge代理モデルとUCBで座標マスクを逐次提案
5. 探索に使っていないMNIST公式テストデータで最終評価

テストデータは最終評価だけに使われ、TPE・座標探索には使われません。候補ごとに
MLPを学習し直しますが、TPは更新しません。

ここでTPを更新しないのは、全ピクセル候補を同じ光学条件で比較するための
最適化内部処理です。独立したTP固定評価モードや実行コマンドはありません。
推奨座標を使う本実験では`basic_cspsa.py`を実行し、TPとMLPを再学習します。

出力先：

```text
c-SPSA/results/pixel_optimization_Nslm..._<日時>/
├── execution_log.txt
└── recommended_config.txt
```

以降の評価・再学習コマンドはこのディレクトリのログから、元TP、入力数、座標、
MLP構成を自動読取します。座標をconfig.pyへ貼り付ける必要はありません。

## 座標最適化の精度を高める

「精度」には、最高検証精度を上げることと、別データ・別MLP初期値でも再現する
座標を得ることの2つがあります。後者を優先し、まず検証データと評価回数を増やして
から探索範囲を広げてください。

### 各パラメータの効果

| 設定 | 精度・探索への効果 | 処理時間への影響 |
|---|---|---|
| `PIXEL_SEARCH_TRIALS` | 入力数`N_in`を細かく探索 | `+1`でMLP学習が`MASK_SEEDS`数だけ増える |
| `PIXEL_SEARCH_MASK_SEEDS` | TPE評価と最終評価のMLP初期値依存を低減 | シードを1個追加すると、TPEで`TRIALS`回＋最終評価1回増える |
| `PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS` | MLP学習が安定 | 訓練バッチ数がほぼ枚数比例で増える。特徴メモリも増える |
| `PIXEL_SEARCH_VALIDATION_SIZE_PER_CLASS` | 検証精度の刻みと揺れを小さくする | 各epochの検証時間がほぼ枚数比例で増える |
| `PIXEL_SEARCH_TEST_SIZE_PER_CLASS` | 最終精度の信頼性を上げる | 探索時間は変わらず、特徴取得と最終評価だけ増える |
| `PIXEL_SEARCH_EPOCHS` | MLPの学習不足を防ぐ | early stopping前なら増えない。上限まで学習する場合はepoch比例 |
| `PIXEL_SEARCH_EARLY_STOPPING_PATIENCE` | 一時的な停滞で終了するのを防ぐ | 値を増やした分だけ候補ごとのepochが延びる可能性 |
| `PIXEL_SEARCH_BATCH_SIZE` | 勾配推定の安定性と速度のバランスを変更 | 大きいほど更新回数は減るが、メモリ使用量が増える |
| `PIXEL_COORD_FREQUENCY_MASKS` | 座標の出現頻度・精度寄与が安定 | `+1`でMLP学習が1回増える。座標品質向上で最優先 |
| `PIXEL_COORD_CANDIDATE_POOL_SIZE` | 良い座標を候補から落としにくい | MLP学習回数は不変。代理モデルの次元・メモリ・予測時間が増える |
| `PIXEL_COORD_BO_INITIAL_MASKS` | 代理モデルの初期データが安定 | `+1`でMLP学習が1回増える |
| `PIXEL_COORD_BO_TRIALS` | BOがより多くのマスクを実測評価 | `+1`でMLP学習が1回増える。座標品質向上で最優先 |
| `PIXEL_COORD_PROPOSAL_POOL_SIZE` | 各BO反復で比較する未評価候補が増える | MLP学習回数は不変。候補生成・代理予測時間がほぼ候補数比例 |
| `PIXEL_COORD_UCB_BETA` | 大きいほど未知座標、小さいほど既知の高精度領域を重視 | 評価回数は不変で、時間への影響はほぼない |
| `PIXEL_COORD_ELITE_FRACTION` | 頻度事前に使う上位マスクの範囲を変更 | 評価回数は不変で、時間への影響はほぼない |
| `PIXEL_COORD_PRIOR_MIX` | 大きいほど頻度事前、小さいほど一様探索を重視 | 評価回数は不変で、時間への影響はほぼない |
| `PIXEL_COORD_ORIGINAL_PRIOR_WEIGHT` | 元の学習座標をどれだけ優先するか変更 | 評価回数は不変で、時間への影響はほぼない |
| `PIXEL_COORD_RANDOM_SEED`, `...MODEL_SEED` | 結果の再現・別シードでの安定性確認 | 1実行の時間は不変。複数回実行すれば実行回数に比例 |

### 処理時間の見積もり

MLPを学習する回数は、概ね次の式で決まります。キャッシュにより同じマスクが出た場合は
少し減ることがあります。

```text
入力数TPE      = PIXEL_SEARCH_TRIALS × len(PIXEL_SEARCH_MASK_SEEDS)
座標探索       = FREQUENCY_MASKS + BO_INITIAL_MASKS + BO_TRIALS
最終テスト評価 = len(PIXEL_SEARCH_MASK_SEEDS)
合計           = 上記3項の和
```

現在の既定値では、`200×3 + 64+24+40 + 3 = 731回`です。実測ログ
`pixel_optimization_Nslm128_Nccd128_20260829_163526_025116`では、座標探索128回が
259.8秒、全工程が1360.9秒でした。座標候補1回あたりは平均約2.0秒ですが、実際には
early stoppingまでのepoch数、CPU/GPU、訓練枚数で変わります。

変更後の概算は、同じPC・データ数なら次で求められます。

```text
座標探索時間 ≈ 過去ログの1マスク平均時間
             × (FREQUENCY_MASKS + BO_INITIAL_MASKS + BO_TRIALS)
```

訓練枚数を2倍にすると1候補の時間も概ね増えますが、early stoppingのepoch数が変わる
ため厳密な比例にはなりません。まず少数試行を実行し、ログの各`[COORD] ... time=`から
自分のPCでの平均時間を測ってから大規模設定へ移行してください。

### 推奨：標準設定

現在値より探索を広げつつ、計算量を抑える設定です。

```python
PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS = 500
PIXEL_SEARCH_VALIDATION_SIZE_PER_CLASS = 200
PIXEL_SEARCH_TEST_SIZE_PER_CLASS = 200
PIXEL_SEARCH_EPOCHS = 150
PIXEL_SEARCH_EARLY_STOPPING_PATIENCE = 15
PIXEL_SEARCH_MASK_SEEDS = (100, 200, 300)

PIXEL_COORD_FREQUENCY_MASKS = 128
PIXEL_COORD_CANDIDATE_POOL_SIZE = 1024
PIXEL_COORD_BO_INITIAL_MASKS = 48
PIXEL_COORD_BO_TRIALS = 100
PIXEL_COORD_ELITE_FRACTION = 0.20
PIXEL_COORD_UCB_BETA = 1.5
PIXEL_COORD_PROPOSAL_POOL_SIZE = 1024
PIXEL_COORD_PRIOR_MIX = 0.6
PIXEL_COORD_ORIGINAL_PRIOR_WEIGHT = 1.5
```

座標探索のMLP評価は、現在の`64 + 24 + 40 = 128回`から
`128 + 48 + 100 = 276回`へ増え、同じ1候補時間なら座標探索は約2.16倍です。
上記実測の約2.0秒/候補をそのまま使うと約9.3分ですが、この設定では訓練枚数と
epoch上限も増やすため、実時間はそれより長くなります。全MLP学習回数は
`600 + 276 + 3 = 879回`で、既定731回の約1.20倍です。

### 推奨：精度優先設定

実行時間より探索の網羅性と安定性を優先する設定です。

```python
PIXEL_SEARCH_TRAIN_SIZE_PER_CLASS = 1000
PIXEL_SEARCH_VALIDATION_SIZE_PER_CLASS = 300
PIXEL_SEARCH_TEST_SIZE_PER_CLASS = 300
PIXEL_SEARCH_EPOCHS = 200
PIXEL_SEARCH_EARLY_STOPPING_PATIENCE = 20
PIXEL_SEARCH_MASK_SEEDS = (100, 200, 300, 400, 500)

PIXEL_COORD_FREQUENCY_MASKS = 512
PIXEL_COORD_CANDIDATE_POOL_SIZE = 2048
PIXEL_COORD_BO_INITIAL_MASKS = 128
PIXEL_COORD_BO_TRIALS = 320
PIXEL_COORD_ELITE_FRACTION = 0.15
PIXEL_COORD_UCB_BETA = 2.0
PIXEL_COORD_PROPOSAL_POOL_SIZE = 4096
PIXEL_COORD_PRIOR_MIX = 0.6
PIXEL_COORD_ORIGINAL_PRIOR_WEIGHT = 1.0
```

座標探索だけで`512 + 128 + 320 = 960回`MLPを学習します。さらに入力数探索は
`PIXEL_SEARCH_TRIALS × len(PIXEL_SEARCH_MASK_SEEDS)`回なので、現在の200試行なら
最大1,000回です。全MLP学習回数は`1000 + 960 + 5 = 1965回`で、既定の約2.69倍です。
同じ約2.0秒/候補でも座標探索だけで約32分ですが、訓練枚数は既定の約3.3倍、
epoch上限も2倍なので、実際の全工程は数時間規模になる可能性があります。

### 調整の順序

1. `VALIDATION_SIZE_PER_CLASS`を200～300へ増やし、検証精度の揺れを減らす
2. `FREQUENCY_MASKS`と`BO_TRIALS`を増やす
3. `PROPOSAL_POOL_SIZE`を増やす（MLP評価回数を増やさず改善しやすい）
4. 評価数と一緒に`CANDIDATE_POOL_SIZE`を広げる
5. 探索が局所化するなら`UCB_BETA`を上げ、頻度事前が強すぎるなら`PRIOR_MIX`を下げる

単一の探索結果だけで決めず、`PIXEL_COORD_RANDOM_SEED`と
`PIXEL_COORD_MODEL_SEED`を変えて複数回実行し、推奨座標の重なりと未使用テスト精度を
比較してください。現在の実装は各候補マスクを1つのMLPシードで評価するため、探索中の
最高検証精度には選択バイアスが含まれます。最終テスト精度を見て探索条件を選び直すと、
テストデータも事実上探索へ使うことになるため避けてください。

## 最適化座標とランダム座標の公平な比較

次の2コマンドは、同じ最適化ログから入力数とMLP構成を読み、同じ初期TP・同じ
クラスタ分割を使います。違いはCCD座標だけです。

最適化座標：

```powershell
uv run python c-SPSA\scripts\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\<pixel_optimization実行名>
```

ランダム座標：

```powershell
uv run python c-SPSA\scripts\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\<pixel_optimization実行名> --random-pixel-coordinates
```

`INITIAL_PHASE_SEED`、`CLUSTER_KMEANS_SEED`、`NUM_CLUSTERS`を両実行で変えないで
ください。ログの`クラスタ分割ID`が同じなら画素所属まで一致しています。
`PIXEL_SELECTION_SEED = None`ではランダム座標だけが実行ごとに変わります。

## 実機実行

MATLAB Engineを確認します。

```powershell
uv run python -c "import matlab.engine; print('MATLAB Engine OK')"
```

`matlab_init.m`と`slm_camera_sync_realimag_phase4.m`があるフォルダを指定します。

```powershell
$env:CSPSA_MATLAB_DIR = "D:\path\to\vscode_matlab"
```

`slm_camera_sync_realimag_phase4.m`内の`save_dir`も同じ場所にしてください。異なると
Pythonが`intensity.npy`を見つけられずタイムアウトします。SLM番号、露光、ゲイン、
カメラROIはMATLAB側で設定します。CCD出力は`CCD_SIZE × CCD_SIZE`である必要があります。

最初は`TRAIN_SIZE_PER_CLASS`、`TEST_SIZE_PER_CLASS`、`EPOCHS`を小さくして撮影経路を
確認してから本実験を行ってください。実機の詳細手順はコード内のconfig.pyと
`modules_basic/optics.py`のdocstringにも記載しています。

## ログと再現性

各resultsディレクトリの`execution_log.txt`には次を保存します。

- 実行コマンドと自動設定された主要config
- TPの初期化シードとc-SPSA更新条件
- ピクセル座標の読取元
- 初期TPシードとクラスタ分割ID
- 学習・評価結果、例外、実行時間、終了コード

`recommended_config.txt`には最適化結果と、その結果を使ってsim・realで再学習する
2種類のコマンドを保存します。

## 位相確認とSphinx

最新の保存位相を確認：

```powershell
uv run python c-SPSA\scripts\inspect_phase.py
```

指定ファイルを確認：

```powershell
uv run python c-SPSA\scripts\inspect_phase.py c-SPSA\results\<実行名>\W_phase_final.pth
```

ドキュメント生成：

```powershell
uv run sphinx-build -b html c-SPSA\docs c-SPSA\docs\_build\html
```

生成先は`c-SPSA/docs/_build/html/index.html`です。

## Git管理外のデータ

| 対象 | 理由 | 復元・対応 |
|---|---|---|
| `.venv/` | 環境依存・大容量 | `uv sync` |
| `*/data/MNIST/` | 再取得可能 | 実行時に自動取得 |
| `c-SPSA/data/TM/` | 約2GB、GitHub上限超過 | 外部ストレージへ要バックアップ |
| `*/results/*/` | 実行生成物 | 必要な結果は別途保存 |
| `*.pth` | 学習済みモデル | 必要なモデルは別途保存 |
| `docs/_build/` | 再生成可能 | Sphinxで再生成 |

実測TMの`real_TM_*.npy`と`imag_TM_*.npy`は再生成コストが高いため、Gitとは別に
必ずバックアップしてください。TMがないsim実行ではランダムTMが生成されます。
