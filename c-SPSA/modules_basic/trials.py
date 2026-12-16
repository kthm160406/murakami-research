"""試行（初期TP・学習の乱数・座標シードの組）の定義。

ピクセル数の最適化・座標の最適化・精度比較実験は、どれも「同じ候補を
何回か学習し直して精度のばらつきを測る」。その i 回目に使う乱数をまとめたのが
:class:`Trial` で、試行番号 i だけから決まる。

* 同じ候補の中では試行ごとに違う値を使う（ばらつきを測るため）
* 候補どうしでは同じ試行番号に同じ値を使う（公平に比べるため）

段階ごとに使う試行番号は :mod:`~modules_basic.config` の
``PIXEL_COUNT_TRIALS`` などで決める。最適化に使った試行で最終評価をすると
精度を高く見積もるため、:func:`check_trial_groups` で重なりを禁止する。
"""
from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class Trial:
    """試行番号から決まる乱数シードの組。

    Attributes:
        index (int): 試行番号（1始まり）。
        phase_seed (int): 初期TPのシード。クラスタ分割も初期TPから決まる。
        training_seed (int): :func:`~modules_basic.pixel_optimization.seed_everything`
            に渡すシード。MLP初期化・バッチ順序・SPSA摂動・クラスタ選択を決める。
        pixel_seed (int): 段階1の座標と、精度比較のランダム座標を決めるシード。
    """

    index: int
    phase_seed: int
    training_seed: int
    pixel_seed: int


def make_trials(indices):
    """試行番号の列から :class:`Trial` の組を作る。

    試行1の初期TPは従来の ``INITIAL_PHASE_SEED`` と同じになり、学習シードと
    座標シードは ``compare_pixel_coordinates.py`` の従来の規則（9000+i、1000+i）
    と同じになる。

    Raises:
        ValueError: 試行番号が空、1未満、または重複しているとき。
    """
    indices = tuple(int(index) for index in indices)
    if not indices:
        raise ValueError("試行番号を1つ以上指定してください")
    if min(indices) < 1:
        raise ValueError(f"試行番号は1以上にしてください: {indices}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"試行番号が重複しています: {indices}")
    return tuple(
        Trial(
            index=index,
            phase_seed=config.TRIAL_PHASE_SEED_BASE + index - 1,
            training_seed=config.TRIAL_TRAINING_SEED_BASE + index,
            pixel_seed=config.TRIAL_PIXEL_SEED_BASE + index,
        )
        for index in indices
    )


def check_trial_groups():
    """段階ごとの試行番号が、最終評価と探索で重なっていないかを検査する。

    探索（段階1・段階2の評価値）どうしは重なってよい。段階2の最終確認と
    段階3の比較は、他のどの段階とも重なってはいけない。ただし
    ``config.COMPARISON_ALLOW_SEARCH_OVERLAP`` が ``True`` なら、段階3の比較と
    探索の重なりだけは止めずに警告する。

    初期TPで画素を選ぶ方式の検証（``SELECTION_COMPARISON_TRIALS``）は、
    探索と段階2の最終確認に重なってはいけない。どれとも独立した比較なので、
    段階3の比較との重なりは問わない。
    """
    search = set(config.PIXEL_COUNT_TRIALS) | set(config.COORD_EVAL_TRIALS)
    final = set(config.COORD_FINAL_TRIALS)
    comparison = set(config.COMPARISON_TRIALS)
    selection = set(config.SELECTION_COMPARISON_TRIALS)
    overlaps = {
        "COORD_FINAL_TRIALS と探索": final & search,
        "COMPARISON_TRIALS と探索": comparison & search,
        "COMPARISON_TRIALS と COORD_FINAL_TRIALS": comparison & final,
        "SELECTION_COMPARISON_TRIALS と探索": selection & search,
        "SELECTION_COMPARISON_TRIALS と COORD_FINAL_TRIALS": selection & final,
    }
    for name, overlap in overlaps.items():
        if not overlap:
            continue
        if name == "COMPARISON_TRIALS と探索" and config.COMPARISON_ALLOW_SEARCH_OVERLAP:
            print(f"[WARN] {name} の試行番号が重なっています: {sorted(overlap)}。"
                  "探索に使った試行では最適化座標の精度が高く出ます")
            continue
        raise ValueError(f"{name} の試行番号が重なっています: {sorted(overlap)}")


def trial_table(trials):
    """``settings.json`` に残すための試行一覧。"""
    return [
        {
            "index": trial.index,
            "phase_seed": trial.phase_seed,
            "training_seed": trial.training_seed,
            "pixel_seed": trial.pixel_seed,
        }
        for trial in trials
    ]
