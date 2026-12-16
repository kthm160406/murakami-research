# 検証計画：初期TPの強度で入力ピクセルを選ぶ方式

作成：2026-12-16　／　実行する場所：GPU搭載の別PC（sim）

学習を始める前に、初期TPで訓練画像を順伝搬し、クラスを見分けやすい CCD 画素の上位 N 個を MLP の入力にする。この選び方がランダム座標より「速く・安定して」学習できるかを、sim で確かめる。

この文書だけで別PCで作業を始められるように、背景・実装すること・実験・判断基準・出力をまとめる。コマンドはすべてリポジトリルートで実行する（README.md と同じ）。

---

## 1. 背景

### これまでの結果

| 段階 | 結果 |
|---|---|
| 1 ピクセル数 | ランダム座標でも52画素で、30試行すべての検証精度が95%以上（平均96.01%） |
| 2 座標の探索 | 探索中の評価値は最高97.51%。しかし探索に使っていない試行31〜40では採用マスク96.05%で、ランダム座標（96.01%）とほぼ同じ |
| 3 比較（sim） | 最適化座標が10回中10回上回る（+0.44 ± 0.13 pt）。ただし探索に使った試行1・3で差が特に大きい（+1.15 pt）。除くと +0.26 ± 0.06 pt |
| 3 比較（実機） | 最適化座標が下回る（−2.66 ± 1.94 pt、5回中1回だけ上回る）。最適化座標では数字3の精度が低い |

### ここから考えたこと

- TP は学習で、選んだ画素へ識別しやすい光を送るように変わる。そのため、どこを選んでも最終精度はあまり変わらない（段階2）。
- ただし完全には吸収されない。探索に使った試行1・3では、20エポック学習した後も +1.15 pt の差が残った。つまり**座標の良さは、座標だけでなく初期TPとの組み合わせで決まる**。
- それなら、試行ごとに**その初期TPで識別しやすい画素**を選べば、BO（約10日）を使わずに、順伝搬1回で同じような効果が得られるかもしれない。
- 実機でも、初期TPで訓練画像を1回撮るだけで選べる（約1,200撮影、約13分）。sim の透過行列を使わないので、実機の比較で起きた sim と実機のずれの問題を避けられる。

### 先輩版との違い

先輩版（`c-SPSA/legacy/hashiguchi_modules/pixel_selection.py` の `select_by_fisher`、`PIXEL_SELECT_MODE = 'fisher'`）にほぼ同じ方式がある。

| | 先輩版 | 今回 |
|---|---|---|
| いつ選ぶか | Epoch 1 が終わった後 | 学習を始める前 |
| 選ぶのに使う強度 | Epoch 1 の間に変わっていく位相で撮った強度をまとめたもの | 初期TPを固定して撮った強度 |
| Epoch 1 の分類器 | 選ぶまで仮の分類（領域平均の argmax） | 最初から選んだ画素で MLP を学習 |
| 点数 | Fisher 比 | 同じ式（下記） |
| 画素の間隔 | チェビシェフ距離 10px 以上（`FISHER_MIN_DIST = 10`、スペックル約9px） | 同じ考え方。値は sim で確かめる |

基本版（`modules_basic/pixel_selection.py` の冒頭の説明）では、「選択が最適化前の位相に左右される」「実機では選択の質が安定しない」という理由で、この方式を外してランダムにしている。今回は、TP を固定した状態で測るので条件がはっきりしている。先輩版でランダムと比べた結果は、リポジトリには残っていない。

---

## 2. 仮説と、確かめる順番

| | 仮説 | 見るもの |
|---|---|---|
| H1 | 初期TPで選ぶと、ランダムより序盤の学習が速い | エポックごとの検証精度、95%に届くまでのエポック数 |
| H2 | 最終精度が高く、試行間のばらつきが小さい | 20エポック後の検証精度の平均・標準偏差・最低値 |
| H3 | 95%に必要な画素数が減る | 段階1と同じ判定（30試行すべてが95%以上の最小N） |
| H4 | 効くのは「その試行の初期TPに合わせたから」 | 別の初期TPで選んだ画素（`fisher_mismatch`）との比較 |
| H5 | 学習で TP は、選んだ画素へ識別の情報を集める（前提の確認） | 学習前後の Fisher 比の変化、上位画素の入れ替わり |

---

## 3. 選び方

### 3.1 選ぶのに使う画像と強度

- 画像：学習の母集団（`split_search_data` が返す `search_index_map`）の各クラス**先頭300枚**（計1,200枚）。`subset_with_offset(train_dataset, search_index_map, 0, 300)` で取り出す。乱数を使わないので、学習の乱数に影響しない。
  - **検証画像とテスト画像は使わない**（判断に使う画像で選ぶと、精度を高く見積もってしまう）。
- 強度：その試行の初期TP（`trial.phase_seed`）で撮る。`pixel_optimization.capture_feature_pool(optical, images, phase, batch_size)` がそのまま使える（量子化・画像ごとの [0, 10] 正規化まで、MLP が見るのと同じ値になる）。
- 撮影数：1,200枚。学習1回（51,920撮影）の約2%。

### 3.2 点数（Fisher 比）

画素 p について、クラス c の平均を μ_c(p)、分散を σ_c²(p) とする（先輩版と同じ式）。

```
F(p) = Σ_{i<j} (μ_i(p) − μ_j(p))²  /  ( Σ_c σ_c²(p) + 1e-8 )
```

- 平均の差だけで選ばない（明るい画素ほど差も大きく出て、明るさで選ぶのと同じになるため）。
- クラスの組ごとの点数 F_ij(p) = (μ_i − μ_j)² / (σ_i² + σ_j² + 1e-8) も計算しておく（`fisher_pair` で使う）。

### 3.3 比べる方式

| 方式名 | 選び方 | 役割 |
|---|---|---|
| `random` | `subset_columns(16384, N, trial.pixel_seed)`（段階1と同じ座標） | 基準 |
| `fisher_top` | F(p) の上位 N 個（間隔の制約なし） | 一番単純な形 |
| `fisher_dist` | F(p) の高い順に、選んだ画素とのチェビシェフ距離が d 未満なら飛ばす | **本命**。同じスペックルの粒から重ねて選ばない |
| `fisher_pair` | 6つのクラスの組で順番に、その組の F_ij の高い画素を1つずつ取る（間隔の制約あり） | 見分けやすい組（例：0と1）に偏らないか。数字3が弱かった件の確認 |
| `fisher_mismatch` | `fisher_dist` と同じ選び方を、**別の初期TP**（シード = `trial.phase_seed + 10000`）で撮った強度で行う。学習はその試行の初期TPで行う | H4 の対照。これがランダムと同じなら、効いているのは「初期TPに合わせたこと」 |
| `optimized`（任意） | 段階2の採用マスク（`load_pixel_optimization_result(<coordinate_search_…>)`） | BO の結果との比較 |

- 間隔 d の既定は 10px（先輩版と同じ）。CCD 128×128 で d=10 なら約160点まで置けるので、N=52 では足りる。実装したら、初期TPの強度の自己相関からスペックルの大きさを測り、値をログに残す（d を変えるときの根拠にする）。
- 高い順に貪欲に取るので、**少ない N の選択は多い N の選択に含まれる**（段階1のランダム座標と同じ性質）。
- 間隔の制約で N 個そろわない場合は、止めて理由を出す（黙って制約をゆるめない）。

---

## 4. 実装すること

### 4.1 新しいモジュール `c-SPSA/modules_basic/initial_tp_selection.py`

| 関数 | 中身 |
|---|---|
| `initial_phase(seed)` | `Trainer` と**同じ式**で初期TPを作る（CPU の `torch.Generator` で `torch.rand(SLM, SLM) * 2π`、その後 `config.DEVICE` へ）。`Trainer.__init__` もこれを呼ぶように直し、作り方を1か所にする |
| `selection_images(train_dataset, search_index_map, n_per_class)` | 3.1 の画像（`subset_with_offset` を使う） |
| `fisher_scores(features, labels)` | 3.2 の F(p)。`features` は `(画像数, CCD²)`。戻り値 `(CCD²,)` |
| `pairwise_fisher_scores(features, labels)` | クラスの組ごとの F_ij(p)。戻り値 `(組の数, CCD²)` |
| `select_dispersed(scores, n, min_dist)` | 高い順・チェビシェフ距離 `min_dist` 以上で n 個。`min_dist=0` なら単純な上位 n 個 |
| `select_pairwise(pair_scores, n, min_dist)` | 3.3 の `fisher_pair` |
| `speckle_size(features)` | 強度の自己相関の半値幅 [px]（ログ用） |
| `select_columns(method, *, optical, images, labels, trial, n, min_dist)` | 方式名から列（画素番号）を返す。点数の配列も返して保存できるようにする |

- docstring は既存のモジュールと同じ Google スタイル・日本語で書く（Sphinx のドキュメントはここから作られる）。

### 4.2 エポックごとの検証精度を取れるようにする

今は、エポックごとには訓練精度しか残らず、検証・テストは学習の最後に1回だけ測っている。H1（速さ）を見るために、次を足す。

- `Trainer`
  - エポックごとの訓練精度を `epoch_accuracy_log` に残す（`_run_epoch` で計算済みの値）。途中経過のファイル（checkpoint）にも入れる。
  - `run(epochs, checkpoint_path=None, on_epoch_end=None)`：エポックが終わるたびに `on_epoch_end(epoch, trainer)` を呼ぶ。
- `JointTpEvaluator.evaluate_trial(columns, trial, *, with_test=False, track_validation=False)`
  - `track_validation=True` なら、`on_epoch_end` で検証精度を測り、`TrialResult` に `validation_curve`（長さ = エポック数）と `train_curve` を入れる。
- **乱数を使わないこと**を必ず守る。検証の撮影は sim では決定的で、`predict` は Dropout を切っているので、学習の乱数を消費しない。テストで「`track_validation` の有無で最終精度が完全に同じ」ことを確かめる（4.6）。

### 4.3 学習後の点数（H5 の確認用）

- 学習が終わった TP（`trainer.W`）で、3.1 と同じ1,200枚をもう一度撮り、全画素の F(p) を計算する。
- 方式ごと・試行ごとに、学習前と学習後の F(p) を `.npy`（16,384個、各64KB）で保存する。

### 4.4 config.py に足す設定

| 設定 | 既定 | 意味 |
|---|---|---|
| `SELECTION_COMPARISON_TRIALS` | `tuple(range(41, 61))` | 実験 E1 の試行（20回） |
| `SELECTION_IMAGES_PER_CLASS` | `300` | 選ぶのに使う画像の枚数（1クラスあたり） |
| `SELECTION_MIN_DIST` | `10` | `fisher_dist`・`fisher_pair` の間隔 [px] |
| `SELECTION_MISMATCH_SEED_OFFSET` | `10000` | `fisher_mismatch` で使う初期TPシードのずれ |

- `trials.check_trial_groups()` に、`SELECTION_COMPARISON_TRIALS` が探索の試行（`PIXEL_COUNT_TRIALS`、`COORD_EVAL_TRIALS`）・`COORD_FINAL_TRIALS` と重ならない検査を足す。41〜60 はどの探索にも使っていない。
- **試行は 41〜60 の連番に固定し、結果を見てから変えない**（`COMPARISON_TRIALS` のように、後から選んだと疑われないようにする）。

### 4.5 新しいスクリプト `c-SPSA/scripts/compare_pixel_selection.py`

`search_pixel_count.py`（`JointTpEvaluator` で学習し、検証で判断・テストは記録だけ）の作りを土台にする。

```powershell
# E1：52画素で方式を比べる（エポックごとの検証精度も記録）
uv run python c-SPSA\scripts\compare_pixel_selection.py --pixels 52 --methods random,fisher_top,fisher_dist,fisher_pair,fisher_mismatch --track-validation

# E2：ピクセル数を変える（試行は段階1と同じ 1〜30）
uv run python c-SPSA\scripts\compare_pixel_selection.py --pixels 12,20,28,36,44,52,60 --methods random,fisher_dist --trials 1-30

# 止まったとき
uv run python c-SPSA\scripts\compare_pixel_selection.py --resume c-SPSA\results\<結果フォルダ>
```

| 引数 | 既定 | 意味 |
|---|---|---|
| `--pixels` | `52` | 入力画素数（カンマ区切りで複数） |
| `--methods` | `random,fisher_dist` | 3.3 の方式名 |
| `--trials` | `SELECTION_COMPARISON_TRIALS` | `41-60` や `1-30` の形 |
| `--min-dist` | `SELECTION_MIN_DIST` | 間隔 [px] |
| `--selection-images` | `SELECTION_IMAGES_PER_CLASS` | 選ぶのに使う画像の枚数 |
| `--track-validation` | なし | エポックごとに検証精度を測る（撮影が約2.3倍になる） |
| `--optimized-mask` | なし | `optimized` 方式に使う段階2の結果フォルダ |
| `--resume` | なし | 済んだ学習を飛ばして続きから |

処理の流れ：

1. MNIST を読み、`split_search_data` で学習の母集団・検証・テストに分ける。`OpticalSystem` は1回だけ作る。
2. 試行ごとに：
   1. 方式ごとに列を決める。**`seed_everything(trial.training_seed)` より前に**選び終える。
   2. 選んだ列・点数・スペックルの大きさを保存する。
   3. `JointTpEvaluator.evaluate_trial(columns, trial, with_test=True, track_validation=...)` で学習・評価する。どの方式も同じ試行なら、初期TP・学習の乱数・クラスタ分割が同じになる。
   4. 学習後の点数を計算する（4.3）。
   5. `runs.jsonl` に1行追記する（再開用）。
3. 方式の順番は、試行ごとに同じ順で回す（同じ試行の全方式がそろってから次の試行へ）。途中で止めても、比べられる組がそろった状態で残るようにするため。
4. 最後に集計する（5章・6章）。

### 4.6 テスト（`c-SPSA/tests/test_initial_tp_selection.py`）

既存のテストと同じく `unittest` で、`tests/sim_fixture.py`（8px・2クラスの小さな sim）を使う。GPU・MATLAB なしで動くこと。

| テスト | 確かめること |
|---|---|
| 初期TP | `initial_phase(seed)` と `Trainer(...).W` が完全に一致する |
| Fisher 比 | 手で計算できる小さなデータで、`fisher_scores` と `pairwise_fisher_scores` の値が合う |
| 間隔 | `select_dispersed` の結果のどの2点もチェビシェフ距離 `min_dist` 以上。`min_dist=0` なら単純な上位 n 個 |
| 入れ子 | 少ない n の選択が、多い n の選択の先頭と一致する |
| 足りないとき | 間隔の制約で n 個そろわないと例外を出す |
| 乱数を汚さない | 選択を挟んでも挟まなくても、`random` 方式の学習結果が完全に同じ |
| 検証の記録 | `track_validation` の有無で、最終の検証・テスト精度が完全に同じ |
| 再開 | 途中で止めて `--resume` しても、止めなかった場合と同じ `runs.jsonl` になる |

テストの実行：

```powershell
uv run python -m unittest discover -s c-SPSA\tests
```

---

## 5. 実験

時間は RTX 5080 で、学習1回 約12〜18秒（README の段階1の見込み）からの見積もり。`--track-validation` を付けると、1回あたり約2.3倍になる。

| 実験 | 内容 | 条件 | 回数 | 時間の見込み |
|---|---|---|---|---|
| E0 | 動作確認 | テストを全部通す。次に `--pixels 52 --methods random,fisher_dist --trials 41-42` を `EPOCHS=2` で動かし、出力をひととおり確かめる | — | 数分 |
| E1 | 本実験（H1・H2・H4・H5） | 52画素、試行41〜60、`random`・`fisher_top`・`fisher_dist`・`fisher_pair`・`fisher_mismatch`、`--track-validation` | 20試行 × 5方式 = 100回 | 約1〜1.5時間 |
| E2 | 画素数（H3） | 12〜60（8刻み）、試行1〜30、`random`・`fisher_dist` | 7 × 30 × 2 = 420回 | 約1.5〜2時間 |
| E3 | 選び方の感度（任意） | 52画素、試行41〜60、`fisher_dist` の d = 0, 5, 10, 15 と、選ぶ画像 100 / 300 / 1000 枚/クラス | 方式ごとに20回 | 1設定 約10分 |

- E2 の `random` は段階1と同じ座標・同じ試行なので、段階1の結果（`pixel_count_search_…`）とほぼ同じ値になるはず。CPU と GPU の違いの確認にもなる。値が大きくずれたら、先に原因を調べる。
- E2 で `fisher_dist` が 44 画素以下でも全試行 95% 以上になりそうなら、境目を 1 刻みで追加する（段階1と同じやり方）。
- 段階2の採用マスクとも比べたい場合は、E1 に `optimized` を足す（`--optimized-mask` に `coordinate_search_…` を渡す。このフォルダは Git 管理外なのでコピーが必要）。

---

## 6. 指標と判断基準（実行前に決めておく）

結果を見てから基準を変えないように、ここで決めておく。**判断は検証精度で行い、テスト精度は記録だけ**にする（段階1・2と同じ）。

| 指標 | 計算 | 判断 |
|---|---|---|
| 主指標：最終の検証精度の差 | 同じ試行どうしの差（`fisher_dist` − `random`）の平均と、95%信頼区間（t分布、20組） | 下限が0より上なら「最終精度でも効果あり」 |
| 速さ | 検証精度が初めて95%以上になったエポック（届かなければ21）の差。エポックごとの検証精度の平均（曲線の下の面積）の差 | 差の95%信頼区間が0を含まなければ「速い」 |
| 安定性 | 20試行の検証精度の標準偏差と最低値 | 標準偏差が小さく、最低値が高ければ「安定」 |
| H4 | `fisher_dist` − `fisher_mismatch` の差 | `fisher_mismatch` ≈ `random` かつ `fisher_dist` > `fisher_mismatch` なら「初期TPに合わせたことが効いている」 |
| H3 | E2 で、30試行すべてが95%以上の最小N（段階1と同じ判定） | `random` の52より小さければ「必要な画素数が減る」 |
| クラス別 | クラスごとの正解率（特に数字3） | `fisher_pair` で数字3が改善するか |

- 上回った回数（20組中）も出す。参考として符号検定の p 値も出す。
- H5 では、次を方式ごとに出す。
  - 選んだ画素の F(p) の平均（学習前 → 学習後）
  - 全画素の F(p) に対する、選んだ画素の F(p) の比（学習前 → 学習後）
  - 学習前と学習後の F(p) の順位相関（スピアマン）
  - 学習前の上位52画素と、学習後の上位52画素の重なり
- `random` でも、学習後に選んだ画素の F(p) が大きく上がっていれば、「TP が選んだ画素へ情報を集める」という前提が確かめられたことになる。

---

## 7. 出力

`c-SPSA/results/pixel_selection_comparison_Nslm128_Nccd128_<日時>/`（既存の結果フォルダと同じ名前の付け方）

```text
pixel_selection_comparison_.../
├── settings.json          # 方式・画素数・試行・学習条件（再開のときに照合）
├── runs.jsonl             # 1回の学習ごとに1行
├── execution_log.txt      # 端末出力（再開すると追記）
├── selection/
│   └── trial41_fisher_dist_N52/
│       ├── columns.json           # 選んだ画素番号、スペックルの大きさ、選ぶのに使った初期TPシード
│       ├── scores_initial.npy     # 学習前の F(p)（16,384個）
│       └── scores_final.npy       # 学習後の F(p)
├── summary.csv            # 1回の学習ごとに1行
├── summary.txt            # 方式ごとの平均・標準偏差・標準誤差・対応のある差・信頼区間
└── excel/                 # BOM付きUTF-8、見出し1行（既存の excel/ と同じ形式）
    ├── selection_summary.csv      # 方式ごとの集計
    ├── selection_trials.csv       # 試行 × 方式の検証・テスト精度
    ├── selection_difference.csv   # 同じ試行どうしの差
    ├── selection_curves.csv       # エポック × 方式の検証精度（平均・標準誤差）
    ├── selection_class.csv        # クラス別の正解率
    ├── selection_scores.csv       # H5 の指標
    └── selection_count_curve.csv  # E2：画素数 × 方式（平均・最低値・合否）
```

`runs.jsonl` の1行に入れるもの：方式、画素数、試行番号、各シード（初期TP・学習・座標・選ぶのに使った初期TP）、検証精度、テスト精度、クラス別正解率、`validation_curve`、`train_curve`、クラスタ分割ID、選んだ列、秒数、デバイス名。

---

## 8. GPU機の準備

1. このリポジトリを最新にする（`git pull`）。
2. 依存関係を入れる：`uv sync`
3. GPU が使えるか確かめる。`False` なら CUDA 版の PyTorch を入れ直す（`config.DEVICE` は CUDA があれば自動で使う）。

   ```powershell
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

4. 実測TMの2ファイルを `c-SPSA/data/TM/` に置く（Git 管理外。各約1GB）。
   - `real_TM_Nslm128_Nccd128.npy`
   - `imag_TM_Nslm128_Nccd128.npy`
5. MNIST は初回に自動で取得される。
6. `config.py` の `SLM_SIZE`・`CCD_SIZE`・`NUM_CLASSES`・`EPOCHS`・`TRAIN_SIZE_PER_CLASS`・`NUM_CLUSTERS`・`TRIAL_*`・`CLUSTER_KMEANS_SEED` が、段階1〜3と同じことを確かめる（変えると段階1の結果と比べられなくなる）。
7. `optimized` 方式を使う場合だけ、`c-SPSA/results/coordinate_search_Nslm128_Nccd128_20261102_155459_914244/` をコピーする（Git 管理外）。

---

## 9. 終わったら

- 結果フォルダを、こちらのPCの `c-SPSA/results/` にコピーする（Git 管理外）。
- グラフは `c-SPSA/results/figs/README.md` の書式（gnuplot、Yu Gothic Bold、赤 `#A4143E` が主役）で作る。候補：
  - エポックごとの検証精度（方式ごとの平均 ± 標準誤差）
  - 同じ試行どうしの差（`fisher_dist` − `random`、`fisher_dist` − `fisher_mismatch`）
  - 画素数と検証精度（段階1の図に `fisher_dist` を重ねる）
  - 選んだ画素の CCD 上の位置（段階2の採用マスクと並べる）
  - 学習前後の F(p) の散布図

---

## 10. 実機へ進むとき（参考）

sim で効果が見えた場合だけ進む。

- 選ぶための撮影は、初期TPで1,200枚（1撮影 約0.65秒として約13分）。学習1回（約9.4時間）に比べれば小さい。
- 実機では雑音がある。同じ1,200枚を2回撮り、上位52画素の重なりと順位相関で、選択が再現するかを先に確かめる。再現しなければ、何回か撮って平均する。
- 約9.4時間の学習の間に光学系が変わると、初期の順位が後半で合わなくなる。毎回同じ入力を撮る基準測定を入れ、変化を記録する。
- 比べる組（`random` と `fisher_dist`）は、同じ時間帯に交互に走らせる。

---

## 11. 決めていないこと

- 間隔 d の値：既定は10px。E3 の結果とスペックルの大きさの測定値を見て決め直す（決め直した場合は、E1 をやり直してから判断する）。
- 選ぶのに使う画像の枚数：既定は300枚/クラス。E3 で 100 / 1000 と比べる。
- 選び直し：学習の途中（例：数エポックごと）に選び直す方式は、今回は扱わない。MLP の入力が変わるため、別の設計が必要になる。
