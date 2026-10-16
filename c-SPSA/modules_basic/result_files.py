"""探索結果の保存・再開・集計と、Excel用CSVの書き出し。

段階1（ピクセル数）と段階2（座標）の探索は数日かかるため、1回の学習が
終わるたびに JSON Lines へ追記し、止まっても続きから再開できるようにする。
再開時は ``settings.json`` と今の設定を照合し、条件が変わっていれば止める。

Excel用CSVの約束
----------------
各結果ディレクトリの ``excel/`` に、Excelで範囲を選ぶだけでグラフにできる
CSVを置く。

* BOM付きUTF-8・CRLF（ダブルクリックで開いても文字化けしない）
* 見出しは1行だけ、単位付きの日本語（そのまま凡例・軸ラベルになる）
* 1列目が横軸、2列目以降が1列1系列
* 平均の隣に標準偏差と標準誤差（誤差範囲の「ユーザー設定」で指定できる）
* 精度は%で小数点以下3桁、欠けている値は空のセル
"""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import config
from .optics import measured_tm_id

#: 結果ディレクトリ内のExcel用CSVの置き場所。
EXCEL_DIR_NAME = "excel"


# ============================================================
# 集計値
# ============================================================

@dataclass(frozen=True)
class Stats:
    """平均・標準偏差・標準誤差などの集計値。

    標準偏差は標本標準偏差（n − 1 で割る）、標準誤差は ``sd / sqrt(n)``。
    1件しかないときは、どちらも ``None``。
    """

    n: int
    mean: float
    sd: float | None
    se: float | None
    min: float
    max: float


def describe(values):
    """数値の列を :class:`Stats` に集計する。"""
    values = [float(value) for value in values]
    if not values:
        raise ValueError("集計する値がありません")
    n = len(values)
    sd = statistics.stdev(values) if n > 1 else None
    return Stats(
        n=n,
        mean=statistics.fmean(values),
        sd=sd,
        se=None if sd is None else sd / math.sqrt(n),
        min=min(values),
        max=max(values),
    )


def pct(value):
    """0〜1の精度を、Excel用に小数点以下3桁の%へ変換する。``None`` はそのまま。"""
    return None if value is None else round(float(value) * 100, 3)


def format_stats(stats, unit="%"):
    """ログ用に ``平均 94.70%  標準偏差 1.20  標準誤差 0.22（30回）`` の形へ整える。

    ``stats`` の値は0〜1の精度として受け取り、%で表示する。
    """
    text = f"平均 {stats.mean * 100:.2f}{unit}"
    if stats.sd is not None:
        text += f"  標準偏差 {stats.sd * 100:.2f}  標準誤差 {stats.se * 100:.2f}"
    return text + f"（{stats.n}回）"


# ============================================================
# Excel用CSV
# ============================================================

def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def write_excel_csv(path, header, rows):
    """Excelでそのまま開けるCSVを書く（BOM付きUTF-8・CRLF・見出し1行）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([_cell(value) for value in row])
    print(f"[SAVE] {path}")


def write_excel_readme(directory, entries):
    """``excel/README.txt`` に、ファイルごとの中身とおすすめのグラフを書く。

    Args:
        directory (pathlib.Path): ``excel/`` ディレクトリ。
        entries (list[tuple[str, str, str]]): ``(ファイル名, 中身, おすすめのグラフ)``。
    """
    lines = ["Excel用CSVの説明", "================", ""]
    for name, content, chart in entries:
        lines += [name, f"  中身: {content}", f"  グラフ: {chart}", ""]
    lines.append("どのファイルも、1列目を横軸、2列目以降を系列として選べばグラフになります。")
    lines.append("誤差範囲は「誤差範囲 → その他のオプション → ユーザー設定」で、"
                 "標準誤差（または標準偏差）の列を指定してください。")
    path = Path(directory) / "README.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="\r\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"[SAVE] {path}")


# ============================================================
# 途中保存と再開
# ============================================================

def append_jsonl(path, record):
    """1行追記し、停電や強制終了でも消えないようディスクへ書き切る。"""
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path):
    """JSON Linesを読む。

    強制終了で途中まで書かれた最終行（改行で終わっていない行）は、ファイルから
    切り取ってから読む。残したままだと、次の追記がその断片の後ろに続いて書かれ、
    以後の読み込みが壊れるため。
    """
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1
        with path.open("r+b") as handle:
            handle.truncate(keep)
        print(f"[WARN] {path.name} の途中で切れた最終行を取り除きました")
        data = data[:keep]
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _normalized(value):
    """タプルとリストの違いなどを無くして比較できる形にする。"""
    return json.loads(json.dumps(value, ensure_ascii=False))


def load_settings(directory):
    """結果ディレクトリの ``settings.json`` を読む。"""
    path = Path(directory) / "settings.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} がありません")
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_settings(directory, settings, resume):
    """新規なら ``settings.json`` を書き、再開なら保存済みの設定と照合する。

    Raises:
        RuntimeError: 再開時に設定が違うとき。違う項目を列挙する。
    """
    path = Path(directory) / "settings.json"
    settings = _normalized(settings)
    if not resume:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        return settings
    saved = load_settings(directory)
    differences = sorted(
        key for key in set(saved) | set(settings)
        if saved.get(key) != settings.get(key)
    )
    if differences:
        details = "; ".join(
            f"{key}: 保存={saved.get(key)!r} 今={settings.get(key)!r}"
            for key in differences
        )
        raise RuntimeError(f"保存済みの設定と今の設定が違うため再開できません: {details}")
    return saved


def new_results_dir(prefix):
    """``results/{prefix}_Nslm{S}_Nccd{C}_{日時}`` を新しく作る。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = config.RESULTS_ROOT / (
        f"{prefix}_Nslm{config.SLM_SIZE}_Nccd{config.CCD_SIZE}_{timestamp}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    return directory.resolve()


def learning_conditions(joint_settings=None):
    """結果の比較・再開で一致していなければならない学習条件。

    simでは実測TMの識別子も含み、実測TMが無ければここで止まる
    （:func:`~modules_basic.optics.measured_tm_id`）。

    Args:
        joint_settings (~modules_basic.mask_evaluators.JointTpSettings, optional):
            探索（段階1・2）の候補学習の条件。省略すると、本番と比較実験
            （``basic_cspsa.py``・段階3）の条件（``EPOCHS`` など）を使う。
    """
    if joint_settings is None:
        sizes = {
            "epochs": config.EPOCHS,
            "train_size_per_class": config.TRAIN_SIZE_PER_CLASS,
            "validation_size_per_class": None,
            "test_size_per_class": config.TEST_SIZE_PER_CLASS,
            "batch_size": config.BATCH_SIZE,
        }
    else:
        sizes = {
            "epochs": joint_settings.epochs,
            "train_size_per_class": joint_settings.train_size_per_class,
            "validation_size_per_class": joint_settings.validation_size_per_class,
            "test_size_per_class": joint_settings.test_size_per_class,
            "batch_size": joint_settings.batch_size,
        }
    return {
        "mode": config.MODE,
        "tm": measured_tm_id() if config.MODE == "sim" else "real",
        "device": config.DEVICE.type,
        "slm_size": config.SLM_SIZE,
        "ccd_size": config.CCD_SIZE,
        "num_classes": config.NUM_CLASSES,
        "num_clusters": config.NUM_CLUSTERS,
        "cluster_kmeans_seed": config.CLUSTER_KMEANS_SEED,
        **sizes,
        "classifier_hidden_dims": list(config.CLASSIFIER_HIDDEN_DIMS),
        "classifier_dropout": config.CLASSIFIER_DROPOUT,
        "classifier_lr": config.CLASSIFIER_LR,
        "spsa": [config.SPSA_A, config.SPSA_ALPHA, config.SPSA_GAMMA,
                 config.SPSA_A0, config.SPSA_C0, config.MOMENTUM, config.GRAD_CLIP],
        "trial_seed_bases": [config.TRIAL_PHASE_SEED_BASE,
                             config.TRIAL_TRAINING_SEED_BASE,
                             config.TRIAL_PIXEL_SEED_BASE],
    }
