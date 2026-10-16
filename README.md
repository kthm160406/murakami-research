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
│   ├── tests/              # MATLAB・GPU不要の内部テスト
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
| `PIXEL_JOINT_TP` | ピクセル最適化で候補ごとにTPを学習し直すか |
| `TRIAL_*`、`*_TRIALS` | 試行ごとの初期TP・学習の乱数・座標シードと、段階ごとに使う試行 |
| `PIXEL_COUNT_*` | 段階1の探索範囲の既定値（下限・上限・刻み） |
| `COORD_*` | 段階2の規模（絞り込み、ベイズ最適化の回数・評価数、最終確認） |

`basic_cspsa.py`の`--mode`と`--pixel-optimization-results`を使うと、`MODE`、
入力数、座標、MLP構成をその実行だけ自動設定できます。config.py自体は書き換えません。

## 最初から実行する手順

以下はすべてリポジトリルートで実行します。`<sim学習結果>`と`<最適化結果>`は、
実行時に表示される`c-SPSA/results/`内のディレクトリ名へ置き換えてください。

### sim：ピクセル数・座標の最適化と比較

詳しくは下の「ピクセル数・座標の最適化（段階1〜3）」の節を参照してください。

1. 環境を準備し、実測TMの2ファイルを`c-SPSA/data/TM/`へ配置します。

   ```powershell
   uv sync
   ```

2. `config.py`の`SLM_SIZE`、`CCD_SIZE`、`NUM_CLASSES`、データ枚数、`EPOCHS`、
   `NUM_CLUSTERS`を確認します。比較が終わるまで`TRIAL_*`と`CLUSTER_KMEANS_SEED`は
   変更しません。

3. 段階1：範囲内の全ピクセル数を学習します。複数のPCで範囲を分けられます。

   ```powershell
   uv run python c-SPSA\scripts\search_pixel_count.py --min 4 --max 120
   ```

4. 段階1：結果をまとめ、要求精度を当てはめて最適なピクセル数を決めます。

   ```powershell
   uv run python c-SPSA\scripts\select_pixel_count.py c-SPSA\results\<段階1の結果> --required-accuracy <要求精度[%]>
   ```

5. 段階2：決めたピクセル数で座標を最適化します（GPU推奨）。

   ```powershell
   uv run python c-SPSA\scripts\search_pixel_coordinates.py --input-pixels <ピクセル数>
   ```

6. 段階3：最適化座標とランダム座標を比較します。

   ```powershell
   uv run python c-SPSA\scripts\compare_pixel_coordinates.py c-SPSA\results\<段階2の結果>
   ```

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

`<最適化結果>`は`c-SPSA/results/coordinate_search_...`（段階2）または
`pixel_optimization_...`（旧方式）のディレクトリです。

| 光学系 | TP | CCD座標 | コマンド |
|---|---|---|---|
| sim | 新規学習 | config | `basic_cspsa.py --mode sim` |
| real | 新規学習 | config | `basic_cspsa.py --mode real` |
| sim | 新規学習 | 最適化座標 | `basic_cspsa.py --mode sim --pixel-optimization-results <最適化結果>` |
| real | 新規学習 | 最適化座標 | `basic_cspsa.py --mode real --pixel-optimization-results <最適化結果>` |
| sim | 新規学習 | 同数のランダム座標 | 上のsimコマンドに`--random-pixel-coordinates`を追加 |
| real | 新規学習 | 同数のランダム座標 | 上のrealコマンドに`--random-pixel-coordinates`を追加 |
| sim/real | 新規学習 | 最適化座標とランダム座標を各N回 | `compare_pixel_coordinates.py <最適化結果> --repeats N` |
| sim | 試行ごとに新規学習 | 範囲内の全ピクセル数 | `search_pixel_count.py --min A --max B` |
| — | — | 要求精度で最適なピクセル数を選ぶ | `select_pixel_count.py <段階1の結果>... --required-accuracy R` |
| sim | 候補ごとに新規学習 | 座標の最適化 | `search_pixel_coordinates.py --input-pixels N` |

実際には各スクリプト名の前へ次を付けます。

```powershell
uv run python c-SPSA\scripts\<スクリプト名と引数>
```

## ピクセル数・座標の最適化（段階1〜3）

MLPに入力するCCDピクセルを、次の3段階で決めて検証します。どの段階も、候補ごとに
TPとMLPを初期状態から学習し直して評価します（TPは固定しません）。

| 段階 | スクリプト | 決めること | 実行環境 |
|---|---|---|---|
| 1 | `search_pixel_count.py` → `select_pixel_count.py` | ピクセル数 | sim（CPU、複数PCで分担可） |
| 2 | `search_pixel_coordinates.py` | 座標 | sim（GPU推奨） |
| 3 | `compare_pixel_coordinates.py` | 最適化座標とランダム座標の比較 | sim / real |

### 学習条件とデータ

候補の学習条件は本番（`basic_cspsa.py`）と同じにします。条件が違うと、探索で選んだ
ピクセルが本番では効かないおそれがあるためです。early stoppingは使いません。

| 項目 | 値 | config |
|---|---|---|
| エポック数 | 20 | `EPOCHS`（`PIXEL_JOINT_TP_EPOCHS`も同じ値） |
| 訓練 | 300枚/クラス（1,200枚/エポック、毎エポック引き直し） | `TRAIN_SIZE_PER_CLASS` |
| 検証 | 980枚/クラス（3,920枚） | `PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS` |
| テスト | 980枚/クラス（3,920枚） | `TEST_SIZE_PER_CLASS` |
| バッチサイズ | 16 | `BATCH_SIZE` |

- 検証画像はMNIST訓練データの各クラス末尾から取り置き、学習には使いません。
  段階1・2の判断（合否・評価値）はすべて検証精度で行います。
- テスト画像はMNIST公式テストデータで、判断には使わず記録だけします。数字0の
  公式テストが980枚しかないため、全クラスを980枚に揃えています。
- 検証3,920枚での精度の測定のぶれは約±0.4ポイントです（精度94%のとき）。
- 1回の学習の撮影数は`2 × 1,200 × 20 + 3,920 = 51,920`枚です。

### 試行

同じ候補を何回か学習し直してばらつきを測ります。試行`i`では、初期TP・学習の乱数・
座標シードをすべて`i`から決めます（`modules_basic/trials.py`）。

| シード | 式 | 試行1の値 | 決めるもの |
|---|---|---|---|
| 初期TP | `TRIAL_PHASE_SEED_BASE + (i − 1)` | 20260829 | 初期TPとクラスタ分割 |
| 学習の乱数 | `TRIAL_TRAINING_SEED_BASE + i` | 9001 | MLP初期化、バッチ順序、SPSAの摂動 |
| 座標 | `TRIAL_PIXEL_SEED_BASE + i` | 1001 | 段階1の座標、段階3のランダム座標 |

- **同じ候補の中では試行ごとに値を変えます。** 初期値によるばらつきを測るためです。
- **候補どうしでは同じ試行番号に同じ値を使います。** 公平に比べるためです。
- 試行1の初期TPは従来の`INITIAL_PHASE_SEED`と同じで、クラスタ分割IDも前タームと
  同じ`230404e888713010`になります。
- 初期TPはCPUの乱数で作ってからGPUへ移します。PyTorchは同じシードでもCPUとGPUで
  乱数が違うため、こうしないとGPU機で初期TPとクラスタ分割が変わってしまいます。

| 段階 | 使う試行（config） | 既定 |
|---|---|---|
| 段階1 ピクセル数 | `PIXEL_COUNT_TRIALS` | 1〜30 |
| 段階2 座標の評価値 | `COORD_EVAL_TRIALS` | 1〜3 |
| 段階2 最終確認 | `COORD_FINAL_TRIALS` | 31〜40 |
| 段階3 比較 | `COMPARISON_TRIALS` | 41〜50 |

最終確認と比較には、探索に使っていない試行を使います（重なると実行を止めます）。
探索に使った試行で評価すると、その試行と相性の良い候補を選んだ分だけ精度を
高く見積もってしまうためです。

### 段階1：ピクセル数（search_pixel_count.py → select_pixel_count.py）

範囲内の全ピクセル数を、全試行で学習します。上限は刻みに乗らなくても必ず含めます。
要求精度はここでは使いません。

```powershell
uv run python c-SPSA\scripts\search_pixel_count.py --min 4 --max 120 --step 8
```

試行`i`の座標は、試行`i`の座標シードで全画素を並べ替えた先頭からピクセル数分です。
そのため試行`i`の中では、少ないピクセル数の座標が多いピクセル数の座標に含まれ
（72画素 ⊂ 120画素）、ピクセル数の違いが「画素を足した効果」だけになります。

複数のPCで同時に進める場合は、範囲を分けてそれぞれのPCで実行し、結果ディレクトリを
1台に集めます。1回の学習の時間はピクセル数によらないので、点の数で分ければ均等です。

```powershell
# PC1
uv run python c-SPSA\scripts\search_pixel_count.py --min 4 --max 60
# PC2
uv run python c-SPSA\scripts\search_pixel_count.py --min 68 --max 120
```

- 1回の学習はCPU（16スレッド）で約15.6分です。1点30回で約8時間、既定の16点で
  1台なら約5日、2台で分担すれば約2.5日です。
- 1台で複数を同時に動かすと、CPUを取り合うだけで全体はほとんど速くなりません。
  分けるときは別々のPCで実行してください。1台で動かす場合は`--threads`で
  スレッド数を分け合います。1プロセスあたり約3GBのメモリを使います。
- 止まった場合は`--resume <結果ディレクトリ>`で続きから再開します。

全範囲が終わったら、結果をまとめて要求精度を当てはめます。

```powershell
uv run python c-SPSA\scripts\select_pixel_count.py c-SPSA\results\<PC1の結果> c-SPSA\results\<PC2の結果> --required-accuracy 93.0
```

- **全試行の検証精度が要求精度以上**のピクセル数を合格とし、それより大きい
  ピクセル数もすべて合格している最小のピクセル数を選びます。小さいピクセル数が
  偶然合格しても選ばないためです。
- `--required-accuracy`を省くと、集計とExcel用CSVだけを出します（要求精度を決める下見）。
  要求精度は、結果を見て都合よく変えないよう、事前に決めて記録しておきます。
- 全試行が揃っていないピクセル数、学習条件や試行が違う結果は判断に使いません。
- 最大のピクセル数でも合格しない場合は、範囲を広げて段階1を追加で実行し、
  その結果も並べて渡します。境界を細かく調べたい場合も、細かい刻みの範囲を追加します。

30試行すべてで合格しても、31回目に下回る可能性は残ります。n試行すべて合格したとき、
1回の学習が要求精度を下回る確率は、95%の確からしさでおよそ`3 ÷ n`以下と言えます
（30試行で約10%、59試行で約5%）。試行を増やすほど最低値は下がりやすくなり、
同じ要求精度でも選ばれるピクセル数は増えます。

### 段階2：座標（search_pixel_coordinates.py）

段階1で決めたピクセル数を固定し、CCDの全画素から座標を探します。

```powershell
uv run python c-SPSA\scripts\search_pixel_coordinates.py --input-pixels 72
```

1つのマスクの評価値は、`COORD_EVAL_TRIALS`（試行1〜3）の検証精度の平均です。
同じマスクは二度学習しません（`evaluations.jsonl`）。

| 手順 | 内容 | 規模（既定） |
|---|---|---|
| 1 絞り込み | 全画素から一様ランダムに選んだマスクを、各画素が約20回登場するまで評価する。ベイズ最適化ではない。含まれると精度が高い傾向の画素を候補にする | `ceil(20 × 16384 ÷ ピクセル数)`マスク（72画素で約4,550）。候補1,024画素 |
| 2 ベイズ最適化 | 候補画素の中で探索する。乱数シードだけを変えて5回行い、候補画素と評価方法は共通 | 1回2,000マスク（初期のランダムなマスク545、逐次提案1,455） |
| 3 再度の最適化 | 5回それぞれの上位10マスクに含まれる画素を候補にし、もう一度探索する | 1,000マスク（逐次提案のみ） |
| 4 最終確認 | 評価値の上位10マスクを、未使用の試行31〜40で学習し直し、検証精度の平均が最大のものを採用する | 10マスク × 10試行 |

ベイズ最適化の1反復では次を行います。

1. 代理モデル（BayesianRidge、候補画素の0/1が特徴量）を学習する。学習データは
   「絞り込みの結果＋その回の結果」で、他の回の結果は使わない（5回を独立にするため）。
2. 次に試すマスクの候補を1,024個作る。半分は事前重み（絞り込みの傾向6割＋一様4割）で
   ランダムに選んだ組、残りはその回の最良マスクの約2割（ピクセル数÷5）を入れ替えた組。
3. UCB（予測平均 + 1.5 × 予測の不確かさ）が最大の候補を1つ選び、実際に学習して評価する。

- 5回の結果は、最良マスクの重なり（`run_overlap.csv`、偶然の目安は`ピクセル数² ÷ 1024`）と、
  上位マスクに選ばれた画素の分布（`pixel_selection_map.csv`）で比べます。どの回でも
  選ばれる画素があれば、探索の偶然によらず効いている画素と言えます。
- 既定の規模では、学習が約4〜5万回（3試行 × 約1.5万マスク＋最終確認100回）になります。
  RTX 5080で約6〜9日、CPUでは現実的でない時間になるため、GPUの使用を前提にします。
- 各反復の後に乱数の状態を保存するので、`--resume <結果ディレクトリ>`で再開しても
  止めなかった場合と同じ順番・同じ結果になります。
- 結果は`basic_cspsa.py --pixel-optimization-results`と`compare_pixel_coordinates.py`が
  そのまま読めます。

### 段階3：比較（compare_pixel_coordinates.py）

最適化座標と、同数のランダム座標を、試行41〜50で10回ずつ交互に学習してテスト精度を
比べます（詳しくは下の「検証：最適化座標とランダム座標の比較」）。試行ごとに初期TPを変え、
同じ試行の2条件では初期TP・学習の乱数を揃えます。統計検定は行わず、平均・標準偏差・
標準誤差と、同じ試行どうしの差、最適化座標が上回った試行数を出します。

### 結果フォルダの構成

すべて`c-SPSA/results/`の下に、`種類_Nslm128_Nccd128_日時`の名前で作ります。

```text
pixel_count_search_.../          # 段階1の実行（PCごとに1つ）
├── settings.json                # 範囲・試行・学習条件（再開とまとめのときに照合）
├── runs.jsonl                   # 1回の学習ごとに1行（ピクセル数、試行、シード、検証・テスト精度、クラスタ分割ID、秒数）
└── execution_log.txt            # 端末出力（再開すると追記）

pixel_count_selection_.../       # 段階1のまとめ（まとめるたびに1つ）
├── execution_log.txt            # 集計、要求精度、合否、「推奨ピクセル数: N」
└── excel/

coordinate_search_.../           # 段階2
├── settings.json
├── execution_log.txt            # 最後に推奨ピクセル数と推奨座標（比較スクリプトはここから読む）
├── evaluations.jsonl            # 評価したマスクごとの評価値
├── bo_run_1.jsonl … bo_run_5.jsonl, rebo.jsonl   # ベイズ最適化の各反復（再開用）
├── final.jsonl                  # 最終確認の候補×試行ごとの精度
└── excel/

coordinate_comparison_.../       # 段階3
├── execution_log.txt, summary.csv, summary.txt
├── excel/
├── optimized_01/ … optimized_10/   # 各試行（中身は basic_cspsa.py 1回分と同じ）
└── random_01/ … random_10/
```

途中で止まったら、同じフォルダを`--resume`に渡します。`settings.json`と今の設定が
違えば、再開せずに止めます。

### Excel用CSV

各段階の結果ディレクトリの`excel/`に、Excelで範囲を選ぶだけでグラフにできるCSVを
出します（BOM付きUTF-8、見出し1行、1列目が横軸、精度は%で小数点以下3桁、欠けている値は
空のセル）。平均の隣に標準偏差（n − 1で割る）と標準誤差（標準偏差 ÷ √回数）の列があるので、
誤差範囲の「ユーザー設定」でそのまま指定できます。ファイルごとの中身とおすすめのグラフは
`excel/README.txt`にあります。

| 段階 | 主なファイル |
|---|---|
| 1 | `pixel_count_curve.csv`（ピクセル数ごとの精度と合否）、`pixel_count_trials.csv`（全試行） |
| 2 | `bo_progress.csv`、`run_best.csv`、`run_overlap.csv`、`pixel_selection_map.csv`、`final_candidates.csv`、`screening_distribution.csv` |
| 3 | `comparison_summary.csv`、`comparison_trials.csv`、`comparison_difference.csv`、`comparison_class.csv` |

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

## 旧方式：学習後のピクセル数・座標最適化（optimize_pixels.py）

以下の`optimize_pixels.py`の節は、段階1〜3より前の方式です。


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

ここでTPを更新しないのは、全ピクセル候補を同じ光学条件で比較するためです。
候補ごとにTPも学習し直したい場合は、次節の`--joint-tp`を使います。
いずれの場合も、推奨座標を使う本実験では`basic_cspsa.py`を実行し、
TPとMLPを最初から再学習します。

出力先：

```text
c-SPSA/results/pixel_optimization_Nslm..._<日時>/
├── execution_log.txt
└── recommended_config.txt
```

以降の評価・再学習コマンドはこのディレクトリのログから、元TP、入力数、座標、
MLP構成を自動読取します。座標をconfig.pyへ貼り付ける必要はありません。

## 旧方式：TPを固定しない最適化（--joint-tp）

既定の最適化は学習済みTPを固定します。`--joint-tp`を付けると、候補ピクセルごとに
TPとMLPをc-SPSAで学習し直します。

```powershell
uv run python c-SPSA\scripts\optimize_pixels.py --joint-tp
```

`config.PIXEL_JOINT_TP = True`にすると既定で有効になります。その状態で1回だけ
TP固定に戻すには`--no-joint-tp`を付けます。

### 2つのモードの違い

| | 既定（TP固定） | `--joint-tp`（TP非固定） |
|---|---|---|
| 候補の評価 | 撮影済み特徴プールの列を抜き出してMLPだけ再学習 | 候補ごとに`basic_cspsa.py`1回分のc-SPSA学習 |
| 撮影枚数 | 探索全体で1回だけ | 1候補あたり`2 × 訓練枚数 × エポック数 + 検証枚数` |
| 候補間で共通なもの | TP・クラスタ分割・光学条件のすべて | 初期TPとクラスタ分割のみ |
| 1候補の所要時間 | 約2秒 | 約1.9分（既定設定・sim・CPU実測） |

`--joint-tp`でも初期TPは`INITIAL_PHASE_SEED`から生成されるため全候補で同一で、
クラスタ分割も一致します。候補間の差はマスクと、そのマスクが生む損失を通じた
c-SPSAの軌跡だけです。`PIXEL_JOINT_TP_MODEL_SEED`がMLP初期化・バッチ順序・
SPSA摂動符号を固定します。

### 入力ファイル

`--joint-tp`は**過去の実行結果に一切依存しません**。読み込むのは次の2つだけで、
MLP構成は`config.py`の`CLASSIFIER_HIDDEN_DIMS`・`CLASSIFIER_DROPOUT`から取ります。

| 入力 | 場所 |
|---|---|
| 実測透過行列 | `c-SPSA/data/TM/real_TM_*.npy`、`imag_TM_*.npy` |
| MNIST | `c-SPSA/data/MNIST/`（自動取得） |

結果ディレクトリを引数に渡しても使用せず、その旨をログに出します。TP固定時は
`W_phase_final.pth`と`classifier_final.pth`が必要なので、この点が大きく違います。

座標探索の候補プールへ優先的に入れる座標も持ちません。TP固定時は
`PIXEL_COORD_ORIGINAL_PRIOR_WEIGHT`で元の学習座標を優遇しますが、これは
学習済みTPがまさにその座標を使って学習されており、TPがその座標に適応して
いることが根拠です。候補ごとにTPを学習し直す場合はその根拠が成り立たず、
元の座標が乱数で選ばれていた場合は「ある1回の実行で引かれた乱数」への依存を
持ち込むことになります。

### 専用の探索規模

1候補の計算量が3桁変わるため、探索規模はTP固定時と共有せず
`PIXEL_JOINT_TP_*`で別に指定します。

| 設定 | 既定値 | 対応するTP固定時の設定 |
|---|---|---|
| `PIXEL_JOINT_TP_TRIALS` | 40 | `PIXEL_SEARCH_TRIALS` (200) |
| `PIXEL_JOINT_TP_MASK_SEEDS` | `(100,)` | `PIXEL_SEARCH_MASK_SEEDS` (3個) |
| `PIXEL_JOINT_TP_FREQUENCY_MASKS` | 96 | `PIXEL_COORD_FREQUENCY_MASKS` (128) |
| `PIXEL_JOINT_TP_BO_INITIAL_MASKS` | 24 | `PIXEL_COORD_BO_INITIAL_MASKS` (48) |
| `PIXEL_JOINT_TP_BO_TRIALS` | 64 | `PIXEL_COORD_BO_TRIALS` (100) |
| `PIXEL_JOINT_TP_CANDIDATE_POOL_SIZE` | 1024 | `PIXEL_COORD_CANDIDATE_POOL_SIZE` (1024) |
| `PIXEL_JOINT_TP_PROPOSAL_POOL_SIZE` | 1024 | `PIXEL_COORD_PROPOSAL_POOL_SIZE` (1024) |

候補学習そのものの条件は次で決めます。1候補の計算量を下げて候補数を稼ぐため、
通常学習（5エポック・300枚/クラス）より軽くしてあります。座標探索で必要なのは
候補の順位であり、絶対精度は最終的に`basic_cspsa.py`で測り直すためです。

| 設定 | 既定値 | 通常学習の対応値 |
|---|---|---|
| `PIXEL_JOINT_TP_EPOCHS` | 5 | `EPOCHS` (5) |
| `PIXEL_JOINT_TP_TRAIN_SIZE_PER_CLASS` | 150 | `TRAIN_SIZE_PER_CLASS` (300) |
| `PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS` | 100 | — |
| `PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS` | 100 | `TEST_SIZE_PER_CLASS` (300) |
| `PIXEL_JOINT_TP_BATCH_SIZE` | `BATCH_SIZE` (16) | `BATCH_SIZE` (16) |
| `PIXEL_JOINT_TP_ACCURACY_THRESHOLD` | 0.90 | `PIXEL_SEARCH_ACCURACY_THRESHOLD` (0.95) |

目標精度を分けているのは、到達できる精度が評価方法で違うためです。TP固定時は
撮影済み特徴に対してMLPだけを最大100エポック学習しますが、`--joint-tp`では
光学位相ごと`PIXEL_JOINT_TP_EPOCHS`回しか学習しません。届かない値にすると
全試行がペナルティ値になり、TPEが入力数を絞れなくなります。

候補評価回数は既定で`40×1 + (96+24+64) + 1 = 225回`、1候補
`2×600×5 + 400 = 6,400`撮影です。実行開始時に候補評価回数・1候補あたりの
撮影枚数・合計撮影枚数がログに出るので、本実行前に必ず確認してください。
探索中は`[COORD]`と`[TPE]`の各行末に`[12/225 平均115s 残り6.8h]`の形で
進捗と残り時間の見積もりが表示されます。

### 実測値と時間の見積もり

SLM=CCD=128px・4クラス・実測TM・CPU（16スレッド）で測定した値です。

```text
1候補 = 2 × 訓練枚数 × エポック数 + 検証枚数 [撮影]
1撮影 ≈ 18 ms
```

既定設定では1候補6,400撮影・約115秒、225候補で**約7.2時間**です。
エポック数は所要時間にほぼ比例します。

| エポック | 訓練150枚/クラス | 訓練300枚/クラス |
|---|---|---|
| 3 | 4.5時間 | 8.6時間 |
| 5（既定） | **7.2時間** | 14.0時間 |
| 10 | 14.0時間 | 1.1日 |
| 20 | 1.1日 | 2.3日 |

`PIXEL_JOINT_TP_ACCURACY_THRESHOLD`はこの到達精度から決めます。
**3エポック**・訓練150枚/クラスでランダムマスクを評価した結果は次のとおりでした。

| `N_in` | 120 | 72 | 24 | 8 |
|---|---|---|---|---|
| 検証精度 | 92.25% | 93.00% | 81.00% | 75.75% |

入力数による差ははっきり出ており、72画素付近で飽和します。到達できるのは
93%程度なので、TP固定時の`PIXEL_SEARCH_ACCURACY_THRESHOLD = 0.95`をそのまま
使うと全試行がペナルティ値になり、TPEが入力数を絞れなくなります。

既定の5エポックではこれより高い精度に届くため、`0.90`はやや緩い設定です。
その分、より少ない入力数が推奨されやすくなります。推奨入力数が想定より
小さく出た場合は、ログの`[TPE]`行で実際に到達している精度を確認し、
最高値の97〜98%程度を目安に引き上げてください。

### データの分け方

候補学習は毎エポック訓練データを引き直すため、「学習に使われうる画像」と
検証画像が重ならないよう、MNIST訓練データの各クラス末尾
`PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS`枚を検証用に取り置き、
残りを学習の母集団としています。最終テストにはMNIST公式テストデータを使い、
探索中は参照しません。

### 注意点

`--joint-tp`では候補の評価値にc-SPSAの学習ばらつきがそのまま乗ります。
`pixel_comparison_real_and_simulation.xlsx`では、初期TPシード・クラスタ分割・
座標をすべて同一にしたsim5回でもテスト精度の標本標準偏差が0.57ポイントあり、
これは最適化座標とランダム座標の差（sim で1.02ポイント）と同じオーダーです。

多数の候補から最高検証精度を選ぶと、良い座標ではなく、たまたま学習が
うまくいった候補を拾う可能性があります。候補数を増やす前に、
`PIXEL_JOINT_TP_MASK_SEEDS`を複数にして候補ごとの平均を取り、
`PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS`を増やして検証精度の揺れを
小さくしてください。どちらも評価回数に比例して時間が増えます。

また、探索が推奨する入力数はクラス数以上に制限されます。`basic_cspsa.py`が
クラス数未満の入力数を扱えないためで、`PIXEL_SEARCH_MIN_INPUT_NODES`が
それより小さい場合は自動で引き上げ、ログに記録します。

## 検証：最適化座標とランダム座標の比較（compare_pixel_coordinates.py）

推奨座標が本当に効くのかを確かめる検証フェーズ用です。1回の実行で
「最適化座標」と「ランダム座標」の学習・推論を指定回数ずつ行い、
全試行を1つの表にまとめます。

```powershell
uv run python c-SPSA\scripts\compare_pixel_coordinates.py c-SPSA\results\<最適化結果>
```

`--repeats N`で、`COMPARISON_TRIALS`の先頭N試行だけを使います。

実機で比較する場合は`--mode real`を付けます。

### 比較の設計

両条件で揃えるもの:

| 揃える対象 | 揃え方 |
|---|---|
| 初期TP | 試行ごとに変える（`COMPARISON_TRIALS`）。同じ試行の2条件では同じ |
| クラスタ分割 | 初期TPと`CLUSTER_KMEANS_SEED`から決まるため、同じ試行の2条件で同じ |
| 入力ピクセル数 | 最適化ログの推奨値 |
| MLP構成 | 隠れ層・Dropout・学習率 |
| 学習の乱数 | 試行ごとに変え、同じ試行の2条件では同じ |

違うのはCCD座標だけです。

| 条件 | 座標 | 試行間の違い |
|---|---|---|
| 最適化座標 | 毎回まったく同じ | 学習の確率性のみ |
| ランダム座標 | 試行ごとに別の座標 | 座標の引き運 + 学習の確率性 |

TPとMLPはどちらの条件でも固定せず、毎回初期化して`basic_cspsa.py`と同じ
条件で学習します。学習の乱数を試行番号で揃えているため、同じ試行番号どうしを
引き算した「対応のある差」も集計されます。これは学習の確率性の影響を打ち消して
座標の効果だけを見る指標です。

### 出力

```text
c-SPSA/results/coordinate_comparison_Nslm..._<日時>/
├── execution_log.txt     # 全試行の端末出力
├── summary.csv           # 試行ごとの1行（精度、クラス別精度、シード、所要時間）
├── summary.txt           # 条件ごとの平均・標準偏差・標準誤差・対応のある差
├── excel/                # Excelでグラフにしやすい集計（README.txt付き）
├── optimized_01/ ... optimized_10/
└── random_01/ ... random_10/
```

各試行のディレクトリの中身は`basic_cspsa.py`1回分と同じです（学習曲線、
混同行列、`W_phase_final.pth`、`classifier_final.pth`など）。

同じ試行の2条件でクラスタ分割IDが一致しているかは自動で検査し、ずれていれば警告します。
sim と real は別々に実行し、`excel/comparison_summary.csv`の行を1つの表に貼り合わせれば
並べたグラフを作れます（`環境`の列で区別できます）。

### 所要時間

1試行の撮影枚数は`2 × 訓練枚数 × エポック数 + テスト枚数`です。現在の設定
（20エポック・訓練1200枚・テスト3920枚）なら1試行51,920撮影で、CPU実測の
18ms/撮影なら約15.6分です。10回×2条件の20試行で**約5.2時間**、実機では
1試行約6.3時間で**約5日**になります。
透過行列の読み込みとMNISTの走査は最初の1回だけです。

## 旧方式：座標最適化の精度を高める（optimize_pixels.py）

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
