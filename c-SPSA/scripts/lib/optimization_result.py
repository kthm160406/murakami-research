"""ピクセル最適化ログから再学習用の入力数・座標・元実行条件を復元する。"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from . import config


#: TP非固定（``--joint-tp``）の最適化ログに現れる目印。
#: この行があれば、探索が過去の学習結果に依存していないことを示す。
STANDALONE_MARKER = "[SETUP] 入力ファイル: 透過行列とMNISTのみ"


@dataclass(frozen=True)
class PixelOptimizationResult:
    """最適化ログに記録されたTP取得元と推奨CCD座標。

    Attributes:
        source_run (pathlib.Path or None): 探索に使った学習結果。
            ``--joint-tp`` は候補ごとにTPを学習し直すため過去の学習結果を
            使わず、その場合は ``None`` になる。MLP構成の取得元が
            チェックポイントか ``config.py`` かがこれで決まる。
    """

    results_dir: Path
    log_path: Path
    source_run: Path | None
    input_pixels: int
    pixel_indices: tuple[int, ...]


def _resolve_source_path(value, log_path):
    """ログ中の絶対パスまたはリポジトリ相対パスを絶対パスにする。"""
    path = Path(value.strip())
    if path.is_absolute():
        return path.resolve()
    repository_root = config.PROJECT_DIR.parent
    repository_candidate = (repository_root / path).resolve()
    if repository_candidate.exists():
        return repository_candidate
    return (log_path.parent / path).resolve()


def load_pixel_optimization_result(requested):
    """最適化resultsディレクトリまたはexecution_log.txtを解析する。

    Args:
        requested (pathlib.Path): ``pixel_optimization_...``ディレクトリ、または
            その中の``execution_log.txt``。

    Returns:
        PixelOptimizationResult: ログから復元した評価条件。
    """
    requested = Path(requested).resolve()
    log_path = requested if requested.is_file() else requested / "execution_log.txt"
    if not log_path.exists():
        raise FileNotFoundError(f"ピクセル最適化ログが見つかりません: {log_path}")

    text = log_path.read_text(encoding="utf-8")
    source_match = re.search(r"^\[SETUP\] 使用する学習結果:\s*(.+)$", text, re.MULTILINE)
    input_match = re.search(r"^推奨ピクセル数:\s*(\d+)\s*$", text, re.MULTILINE)
    indices_match = re.search(
        r"^config貼り付け用:\s*MLP_PIXEL_INDICES\s*=\s*(\([^\r\n]+\))\s*$",
        text,
        re.MULTILINE,
    )
    standalone = STANDALONE_MARKER in text
    missing = []
    if source_match is None and not standalone:
        # TP固定の探索なのに取得元が読めない場合は、ログが途中で切れている
        # 可能性が高い。推奨座標だけ拾って先へ進むと条件を誤る。
        missing.append("使用する学習結果")
    if input_match is None:
        missing.append("推奨ピクセル数")
    if indices_match is None:
        missing.append("MLP_PIXEL_INDICES")
    if missing:
        raise ValueError(
            f"{log_path}から必要な項目を読み取れません: {', '.join(missing)}"
        )

    input_pixels = int(input_match.group(1))
    parsed_indices = ast.literal_eval(indices_match.group(1))
    if not isinstance(parsed_indices, tuple) or not all(
        isinstance(index, int) and not isinstance(index, bool)
        for index in parsed_indices
    ):
        raise ValueError("最適化ログのMLP_PIXEL_INDICESが整数タプルではありません")
    if len(parsed_indices) != input_pixels:
        raise ValueError(
            "最適化ログの推奨ピクセル数と座標数が一致しません: "
            f"pixels={input_pixels}, indices={len(parsed_indices)}"
        )
    available_pixels = config.CCD_SIZE ** 2
    if len(set(parsed_indices)) != len(parsed_indices):
        raise ValueError("最適化ログのMLP_PIXEL_INDICESに重複があります")
    if any(index < 0 or index >= available_pixels for index in parsed_indices):
        raise ValueError(
            f"最適化ログのMLP_PIXEL_INDICESは0～{available_pixels - 1}にしてください"
        )

    source_run = None
    if source_match is not None:
        source_run = _resolve_source_path(source_match.group(1), log_path)
        required = [
            source_run / "W_phase_final.pth",
            source_run / "classifier_final.pth",
        ]
        absent = [path.name for path in required if not path.exists()]
        if absent:
            raise FileNotFoundError(
                f"ログに記録されたTP取得元{source_run}に必要なファイルがありません: "
                f"{', '.join(absent)}"
            )
    return PixelOptimizationResult(
        results_dir=log_path.parent,
        log_path=log_path,
        source_run=source_run,
        input_pixels=input_pixels,
        pixel_indices=parsed_indices,
    )
