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
│   ├── scripts/
│   │   ├── src/            # 実行するmainスクリプト（basic_cspsa.py、compare_pixel_selection.py など）
│   │   │   └── initial_tp_analysis/  # 初期TPによる画素選択の補助解析
│   │   └── lib/            # 機能ごとのモジュールとconfig.py（パッケージ名 lib）
│   ├── tests/
│   │   ├── src/            # mainスクリプトを読み込むテスト（sim_fixture.py もここ）
│   │   └── lib/            # モジュールだけを読み込むテスト
│   ├── legacy/             # 橋口版の参照実装（現行処理から独立）
│   │   ├── src/            # hashiguchi_code.py
│   │   └── lib/            # 橋口版のモジュール
│   ├── docs/               # Sphinxドキュメントと研究の経緯（history.md）
│   ├── data/               # MNIST・FashionMNIST（自動取得）、TM（実測）。Git管理外
│   └── results/            # 実行結果。Git管理外（バックアップは docs/history.md を参照）
├── BP/
└── ch5_architecture_search/ # 参照実装、Git管理外
```

## config.py

主な実験条件は`c-SPSA/scripts/lib/config.py`で設定します。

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

1. 環境を準備し、実測TMの2ファイルを`c-SPSA/data/TM/`へ配置します。段階1〜3の
   スクリプトは、simで実測TMが無いと止まります（実行するPCすべてに必要です）。

   ```powershell
   uv sync
   ```

2. `config.py`の`SLM_SIZE`、`CCD_SIZE`、`NUM_CLASSES`、データ枚数、`EPOCHS`、
   `NUM_CLUSTERS`を確認します。比較が終わるまで`TRIAL_*`と`CLUSTER_KMEANS_SEED`は
   変更しません。

3. 段階1：範囲内の全ピクセル数を学習します。複数のPCで範囲を分けられます。

   ```powershell
   uv run python c-SPSA\scripts\src\search_pixel_count.py --min 4 --max 120
   ```

4. 段階1：結果をまとめ、要求精度を当てはめて最適なピクセル数を決めます。

   ```powershell
   uv run python c-SPSA\scripts\src\select_pixel_count.py c-SPSA\results\<段階1の結果> --required-accuracy <要求精度[%]>
   ```

5. 段階2：決めたピクセル数で座標を最適化します（GPU推奨）。

   ```powershell
   uv run python c-SPSA\scripts\src\search_pixel_coordinates.py --input-pixels <ピクセル数>
   ```

6. 段階3：最適化座標とランダム座標を比較します。

   ```powershell
   uv run python c-SPSA\scripts\src\compare_pixel_coordinates.py c-SPSA\results\<段階2の結果>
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
   uv run python c-SPSA\scripts\src\basic_cspsa.py --mode real --pixel-optimization-results c-SPSA\results\<最適化結果>
   ```

   simのTPを固定して転用する処理ではありません。実機測定に基づいてTPをc-SPSA、
   MLPをAdamで最初から学習します。simで最適化した座標は、実機との光学差により
   必ずしも実機で最適とは限りません。

5. 実機でも座標だけをランダムにした比較を行う場合は、同じ最適化結果へ
   `--random-pixel-coordinates`を追加します。

   ```powershell
   uv run python c-SPSA\scripts\src\basic_cspsa.py --mode real --pixel-optimization-results c-SPSA\results\<最適化結果> --random-pixel-coordinates
   ```

   最適化座標の実行とクラスタ分割IDが一致していることを確認してから精度を比較します。

6. 最適化結果を使わず、config.pyのピクセル数・座標設定で実機学習する場合は
   次を実行します。

   ```powershell
   uv run python c-SPSA\scripts\src\basic_cspsa.py --mode real
   ```

## コマンド早見表

`<最適化結果>`は`c-SPSA/results/02_coordinate_search/coordinate_search_...`（段階2）または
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
uv run python c-SPSA\scripts\src\<スクリプト名と引数>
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
違いは、段階1・2の学習に使う画像から検証用の画像（各クラス980枚）を除くことだけです。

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
- 1回の学習の撮影数は、学習`2 × 1,200 × 20`枚に検証かテストの3,920枚を足した51,920枚です。
  段階1と段階2の最終確認は検証とテストの両方を撮影するので55,840枚です。

### 試行

同じ候補を何回か学習し直してばらつきを測ります。試行`i`では、初期TP・学習の乱数・
座標シードをすべて`i`から決めます（`scripts/lib/trials.py`）。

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
| 段階3 比較 | `COMPARISON_TRIALS` | 1, 3, 44, 47, 54, 55, 57, 60, 64, 73 |

最終確認と比較には、探索に使っていない試行を使います（重なると実行を止めます）。
探索に使った試行で評価すると、その試行と相性の良い候補を選んだ分だけ精度を
高く見積もってしまうためです。

### 段階1：ピクセル数（search_pixel_count.py → select_pixel_count.py）

範囲内の全ピクセル数を、全試行で学習します。上限は刻みに乗らなくても必ず含めます。
要求精度はここでは使いません。

```powershell
uv run python c-SPSA\scripts\src\search_pixel_count.py --min 4 --max 120 --step 8
```

試行`i`の座標は、試行`i`の座標シードで全画素を並べ替えた先頭からピクセル数分です。
そのため試行`i`の中では、少ないピクセル数の座標が多いピクセル数の座標に含まれ
（72画素 ⊂ 120画素）、ピクセル数の違いが「画素を足した効果」だけになります。

複数のPCで同時に進める場合は、範囲を分けてそれぞれのPCで実行し、結果ディレクトリを
1台に集めます。1回の学習の時間はピクセル数によらないので、点の数で分ければ均等です。

```powershell
# PC1
uv run python c-SPSA\scripts\src\search_pixel_count.py --min 4 --max 60
# PC2
uv run python c-SPSA\scripts\src\search_pixel_count.py --min 68 --max 120
```

- 1回の学習はCPU（16スレッド）で約17分です。1点30回で約8.4時間、既定の16点で
  1台なら約5.6日、2台で分担すれば約2.8日です。GPU（RTX 5080）なら1回約12〜18秒、
  全体で約1.5〜2.5時間の見込みです。
- 1台で複数を同時に動かすと、CPUを取り合うだけで全体はほとんど速くなりません。
  分けるときは別々のPCで実行してください。1台で動かす場合は`--threads`で
  スレッド数を分け合います。1プロセスあたり約3GBのメモリを使います。
- 止まった場合は`--resume <結果ディレクトリ>`で続きから再開します。

全範囲が終わったら、結果をまとめて要求精度を当てはめます。

```powershell
uv run python c-SPSA\scripts\src\select_pixel_count.py c-SPSA\results\<PC1の結果> c-SPSA\results\<PC2の結果> --required-accuracy 93.0
```

- **全試行の検証精度が要求精度以上**のピクセル数を合格とし、それより大きい
  ピクセル数もすべて合格している最小のピクセル数を選びます。小さいピクセル数が
  偶然合格しても選ばないためです。
- `--required-accuracy`を省くと、集計とExcel用CSVだけを出します（要求精度を決める下見）。
  要求精度は、結果を見て都合よく変えないよう、事前に決めて記録しておきます。
- 試行が揃っていないピクセル数は、1試行でも要求精度を下回っていれば不合格、そうでなければ
  「未完了」とします。大きい方から見て未完了に当たると、最適なピクセル数を決めずに
  警告します（実行中の範囲や、渡し忘れた結果フォルダがあると気づけるように）。
- 学習条件・試行・TMが違う結果はまとめずに止めます。計算したデバイス（CPU/GPU）が
  違う場合は警告だけ出します（同じ試行の乱数はCPUで引くので、差は数値誤差程度です）。
- 最大のピクセル数でも合格しない場合は、範囲を広げて段階1を追加で実行し、
  その結果も並べて渡します。境界を細かく調べたい場合も、細かい刻みの範囲を追加します。

30試行すべてで合格しても、31回目に下回る可能性は残ります。n試行すべて合格したとき、
1回の学習が要求精度を下回る確率は、95%の確からしさでおよそ`3 ÷ n`以下と言えます
（30試行で約10%、59試行で約5%）。試行を増やすほど最低値は下がりやすくなり、
同じ要求精度でも選ばれるピクセル数は増えます。

### 段階2：座標（search_pixel_coordinates.py）

段階1で決めたピクセル数を固定し、CCDの全画素から座標を探します。

```powershell
uv run python c-SPSA\scripts\src\search_pixel_coordinates.py --input-pixels 72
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

最適化座標と、同数のランダム座標を、`COMPARISON_TRIALS`の10試行で10回ずつ交互に学習してテスト精度を
比べます（詳しくは次の「検証：最適化座標とランダム座標の比較」）。試行ごとに初期TPを変え、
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
├── settings.json, runs.jsonl      # 再開用
├── execution_log.txt, summary.csv, summary.txt
├── excel/
├── optimized_01/ … optimized_10/   # 各試行（中身は basic_cspsa.py 1回分と同じ）
└── random_01/ … random_10/
```

途中で止まったら、同じフォルダを`--resume`に渡します（段階1〜3のすべてで使えます）。
`settings.json`と今の設定が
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

## 検証：最適化座標とランダム座標の比較（compare_pixel_coordinates.py）

推奨座標が本当に効くのかを確かめる検証フェーズ用です。1回の実行で
「最適化座標」と「ランダム座標」の学習・推論を指定回数ずつ行い、
全試行を1つの表にまとめます。

```powershell
uv run python c-SPSA\scripts\src\compare_pixel_coordinates.py c-SPSA\results\<最適化結果>
```

`--repeats N`で、`COMPARISON_TRIALS`の先頭N試行だけを使います。止まった場合は
`--resume <比較の結果フォルダ>`で、済んだ学習を飛ばして続きから再開します。
学習の途中経過も各試行のフォルダの`training_checkpoint.pt`へエポックごとに保存する
ので、1回の学習の途中で止まっても、再開すると最後に保存したエポックの続きから学習します
（失うのは最大1エポック分、実機で約18分）。途中経過から再開した学習は、`summary.csv`の
`resumed_from_epoch`列と`summary.txt`に記録されます。simでは乱数の状態まで戻すので、
止めずに学習した場合と同じ結果になります。実機では、止めていた間の光学系の変化までは
戻せません。
座標を最適化したときと学習条件（エポック数など）が違うと警告します。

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
引き算した「対応のある差」も集計されます。学習の出発点（初期TP・MLPの初期値・乱数）を
揃えて比べる指標ですが、学習が進むと2条件の乱数の使われ方はずれていくので、学習の
確率性を完全に打ち消すものではありません。差の大きさは標準誤差と合わせて読んでください。

### 出力

```text
c-SPSA/results/coordinate_comparison_Nslm..._<日時>/
├── execution_log.txt     # 全試行の端末出力（再開すると追記）
├── settings.json         # 学習条件・試行・最適化結果（再開のときに照合）
├── runs.jsonl            # 1回の学習ごとの記録（再開用）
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

## 通常学習：basic_cspsa.py

simでconfigの座標設定を使う場合：

```powershell
uv run python c-SPSA\scripts\src\basic_cspsa.py --mode sim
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

## 旧方式：optimize_pixels.py

段階1〜3より前の方式です。比較や再現のために残しています。新しく最適化する場合は
段階1〜3を使ってください。

| モード | コマンド | 候補の評価 |
|---|---|---|
| TP固定（既定） | `optimize_pixels.py <basic_cspsa.pyのsim結果>` | 学習済みTPで一度だけ撮影した特徴から、MLPだけを学習し直す |
| TP非固定 | `optimize_pixels.py --joint-tp` | 候補ごとにTPとMLPをc-SPSAで学習し直す（初期TPは`INITIAL_PHASE_SEED`で固定） |

ピクセル数をOptuna TPEで、座標を頻度事前＋BayesianRidge-UCBで探索し、結果を
`pixel_optimization_Nslm..._<日時>/`の`execution_log.txt`と`recommended_config.txt`に
保存します。探索の規模は`PIXEL_SEARCH_*`・`PIXEL_COORD_*`（TP固定）と
`PIXEL_JOINT_TP_*`（TP非固定）で設定します。`--joint-tp`の学習条件は段階1〜3と同じ
（20エポックなど）なので、1候補に約15.6分（CPU）かかります。

## 最適化座標とランダム座標の公平な比較

次の2コマンドは、同じ最適化ログから入力数とMLP構成を読み、同じ初期TP・同じ
クラスタ分割を使います。違いはCCD座標だけです。

最適化座標：

```powershell
uv run python c-SPSA\scripts\src\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\<pixel_optimization実行名>
```

ランダム座標：

```powershell
uv run python c-SPSA\scripts\src\basic_cspsa.py --mode sim --pixel-optimization-results c-SPSA\results\<pixel_optimization実行名> --random-pixel-coordinates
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
`scripts/lib/optics.py`のdocstringにも記載しています。

## ログと再現性

各resultsディレクトリの`execution_log.txt`には次を保存します。

- 実行コマンドと自動設定された主要config
- TPの初期化シードとc-SPSA更新条件
- ピクセル座標の読取元
- 初期TPシードとクラスタ分割ID
- 学習・評価結果、例外、実行時間、終了コード

段階1・2の結果フォルダには、さらに`settings.json`（学習条件・試行・探索の規模）と、
1回の学習ごとの記録（`runs.jsonl`、`evaluations.jsonl`など）を保存します。
`--resume`で再開するときは`settings.json`と今の設定を照合し、違えば止まります。

## 位相確認とSphinx

最新の保存位相を確認：

```powershell
uv run python c-SPSA\scripts\src\inspect_phase.py
```

指定ファイルを確認：

```powershell
uv run python c-SPSA\scripts\src\inspect_phase.py c-SPSA\results\<実行名>\W_phase_final.pth
```

ドキュメント生成：

```powershell
uv run sphinx-build -b html c-SPSA\docs c-SPSA\docs\_build\html
```

生成先は`c-SPSA/docs/_build/html/index.html`です。

## テスト

```powershell
uv run python c-SPSA\tests\run_tests.py
```

`tests/lib`（モジュールだけを読み込むテスト）と`tests/src`（mainスクリプトを読み込むテスト）をまとめて実行します。
MATLAB・GPU・実測TMは不要です。

## Git管理外のデータ

| 対象 | 理由 | 復元・対応 |
|---|---|---|
| `.venv/` | 環境依存・大容量 | `uv sync` |
| `*/data/MNIST/` | 再取得可能 | 実行時に自動取得 |
| `c-SPSA/data/TM/` | 約2GB、GitHub上限超過 | 外部ストレージへ要バックアップ |
| `*/results/*/` | 実行生成物 | 必要な結果は別途保存（2026-12-23 までの結果は `C:\Users\murakami\murakami-research-backup\20261223\results\`、`c-SPSA/docs/history.md` を参照） |
| `*.pth` | 学習済みモデル | 必要なモデルは別途保存 |
| `docs/_build/` | 再生成可能 | Sphinxで再生成 |

実測TMの`real_TM_*.npy`と`imag_TM_*.npy`は再生成コストが高いため、Gitとは別に
必ずバックアップしてください。TMがないsim実行ではランダムTMが生成されます。
