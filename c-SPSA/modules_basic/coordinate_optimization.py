"""固定ピクセル数に対するCCD座標の組合せベイズ最適化。

MLPによるマスク評価は高価なため、最初にランダムマスクを評価して有望座標を
絞り、その後はBayesianRidge代理モデルが予測する検証精度と不確実性を使って
次のマスクを選ぶ。最終テストデータは探索完了後の評価にしか使用しない。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import config
from .pixel_optimization import PixelSearchSettings


@dataclass(frozen=True)
class CoordinateSearchSettings:
    """座標探索の候補数、試行数、獲得関数、乱数設定。"""

    frequency_masks: int
    candidate_pool_size: int
    bo_initial_masks: int
    bo_trials: int
    elite_fraction: float
    ucb_beta: float
    proposal_pool_size: int
    prior_mix: float
    original_prior_weight: float
    random_seed: int
    model_seed: int

    @classmethod
    def from_config(cls, joint_tp=False):
        """全設定値を :mod:`modules_basic.config` から読み込む。

        Args:
            joint_tp (bool): ``True`` なら候補ごとにTPを学習し直す前提で、
                評価回数に直結する設定と、元の座標への事前重みを
                ``PIXEL_JOINT_TP_*`` の値へ置き換える。獲得関数や事前分布の形
                （``UCB_BETA``、``PRIOR_MIX`` など）は計算量に影響せず、
                TP固定かどうかで意味も変わらないため共有する。
        """
        frequency_masks = config.PIXEL_COORD_FREQUENCY_MASKS
        candidate_pool_size = config.PIXEL_COORD_CANDIDATE_POOL_SIZE
        bo_initial_masks = config.PIXEL_COORD_BO_INITIAL_MASKS
        bo_trials = config.PIXEL_COORD_BO_TRIALS
        proposal_pool_size = config.PIXEL_COORD_PROPOSAL_POOL_SIZE
        original_prior_weight = config.PIXEL_COORD_ORIGINAL_PRIOR_WEIGHT
        model_seed = config.PIXEL_COORD_MODEL_SEED
        if joint_tp:
            frequency_masks = config.PIXEL_JOINT_TP_FREQUENCY_MASKS
            candidate_pool_size = config.PIXEL_JOINT_TP_CANDIDATE_POOL_SIZE
            bo_initial_masks = config.PIXEL_JOINT_TP_BO_INITIAL_MASKS
            bo_trials = config.PIXEL_JOINT_TP_BO_TRIALS
            proposal_pool_size = config.PIXEL_JOINT_TP_PROPOSAL_POOL_SIZE
            original_prior_weight = config.PIXEL_JOINT_TP_ORIGINAL_PRIOR_WEIGHT
            model_seed = config.PIXEL_JOINT_TP_MODEL_SEED
        return cls(
            frequency_masks=frequency_masks,
            candidate_pool_size=candidate_pool_size,
            bo_initial_masks=bo_initial_masks,
            bo_trials=bo_trials,
            elite_fraction=config.PIXEL_COORD_ELITE_FRACTION,
            ucb_beta=config.PIXEL_COORD_UCB_BETA,
            proposal_pool_size=proposal_pool_size,
            prior_mix=config.PIXEL_COORD_PRIOR_MIX,
            original_prior_weight=original_prior_weight,
            random_seed=config.PIXEL_COORD_RANDOM_SEED,
            model_seed=model_seed,
        )

    def validate(self, available_pixels, input_nodes):
        """座標探索設定とCCD画素数・固定入力数の整合性を検査する。"""
        positive = (
            self.frequency_masks,
            self.candidate_pool_size,
            self.bo_initial_masks,
            self.bo_trials,
            self.proposal_pool_size,
        )
        if any(value < 1 for value in positive):
            raise ValueError("座標探索のマスク数・候補数・試行数は1以上にしてください")
        if not 1 <= input_nodes <= available_pixels:
            raise ValueError("座標探索の入力ピクセル数がCCD画素数の範囲外です")
        if not input_nodes <= self.candidate_pool_size <= available_pixels:
            raise ValueError(
                "PIXEL_COORD_CANDIDATE_POOL_SIZEは入力数以上、CCD画素数以下にしてください"
            )
        if not 0.0 < self.elite_fraction <= 1.0:
            raise ValueError("PIXEL_COORD_ELITE_FRACTIONは0より大きく1以下にしてください")
        if self.ucb_beta < 0.0:
            raise ValueError("PIXEL_COORD_UCB_BETAは0以上にしてください")
        if not 0.0 <= self.prior_mix <= 1.0:
            raise ValueError("PIXEL_COORD_PRIOR_MIXは0以上1以下にしてください")
        if self.original_prior_weight <= 0.0:
            raise ValueError("PIXEL_COORD_ORIGINAL_PRIOR_WEIGHTは正にしてください")


@dataclass(frozen=True)
class MaskEvaluation:
    """1つの座標マスクとMLP検証精度。"""

    columns: tuple[int, ...]
    validation_accuracy: float


@dataclass(frozen=True)
class CoordinateSearchResult:
    """座標探索で得た最良マスクと探索統計。"""

    columns: torch.Tensor
    validation_accuracy: float
    n_evaluations: int
    candidate_pool: torch.Tensor


@dataclass(frozen=True)
class FixedMaskEvaluation:
    """固定マスクを複数MLPシードで評価した結果。"""

    mean_validation_accuracy: float
    std_validation_accuracy: float
    mean_test_accuracy: float
    std_test_accuracy: float
    validation_accuracies: tuple[float, ...]
    test_accuracies: tuple[float, ...]


def _random_mask(rng, pool, input_nodes, weights=None):
    """候補プールから重複なく固定数の座標を抽出する。"""
    pool = np.asarray(pool, dtype=np.int64)
    probabilities = None
    if weights is not None:
        probabilities = np.asarray(weights, dtype=float)
        probabilities = np.maximum(probabilities, 1e-12)
        probabilities = probabilities / probabilities.sum()
    selected = rng.choice(pool, size=input_nodes, replace=False, p=probabilities)
    return tuple(sorted(int(value) for value in selected))


def _evaluate_mask(columns, evaluator, model_seed, cache, label):
    """固定マスクの検証精度を測定し、同じマスクは再利用する。

    Args:
        columns: 評価するCCD画素インデックス。
        evaluator: :mod:`~modules_basic.mask_evaluators` の評価器。
        model_seed (int): 全マスクを同一条件で比較するための学習シード。
        cache (dict): マスク別の評価結果。同じマスクの再学習を避ける。
        label (str): 進捗表示用のラベル。

    Returns:
        MaskEvaluation: 評価済みマスクと検証精度。
    """
    key = tuple(sorted(int(value) for value in columns))
    if key in cache:
        return cache[key]

    started = time.perf_counter()
    accuracy = evaluator.evaluate(key, model_seed, label=label)
    elapsed = time.perf_counter() - started
    evaluation = MaskEvaluation(key, float(accuracy))
    cache[key] = evaluation
    print(
        f"[COORD] {label}: val={accuracy * 100:.2f}%  time={elapsed:.2f}s"
        f"{evaluator.progress_note()}"
    )
    return evaluation


def _build_frequency_prior(
    evaluations,
    available_pixels,
    pool_size,
    elite_fraction,
    original_columns,
    original_prior_weight,
    rng,
):
    """上位ランダムマスクの頻度と精度寄与から候補座標・事前重みを作る。"""
    accuracies = np.asarray([item.validation_accuracy for item in evaluations])
    counts = np.zeros(available_pixels, dtype=np.int32)
    accuracy_sums = np.zeros(available_pixels, dtype=np.float64)
    for item in evaluations:
        indices = np.fromiter(item.columns, dtype=np.int64)
        counts[indices] += 1
        accuracy_sums[indices] += item.validation_accuracy

    n_elite = max(1, int(math.ceil(len(evaluations) * elite_fraction)))
    elite_items = sorted(
        evaluations, key=lambda item: item.validation_accuracy, reverse=True
    )[:n_elite]
    elite_counts = np.zeros(available_pixels, dtype=np.int32)
    for item in elite_items:
        elite_counts[np.fromiter(item.columns, dtype=np.int64)] += 1

    mean_accuracy = float(accuracies.mean())
    contribution = np.full(available_pixels, -np.inf, dtype=np.float64)
    observed = counts > 0
    contribution[observed] = accuracy_sums[observed] / counts[observed] - mean_accuracy
    elite_rate = (elite_counts + 1.0) / (n_elite + 2.0)
    all_rate = (counts + 1.0) / (len(evaluations) + 2.0)
    score = contribution + (elite_rate - all_rate)

    candidate_list = []
    candidate_set = set()
    for value in np.asarray(original_columns, dtype=np.int64):
        pixel = int(value)
        if 0 <= pixel < available_pixels and pixel not in candidate_set:
            candidate_list.append(pixel)
            candidate_set.add(pixel)
            if len(candidate_list) == pool_size:
                break

    ranked = np.argsort(np.nan_to_num(score, nan=-np.inf))[::-1]
    for value in ranked:
        pixel = int(value)
        if not np.isfinite(score[pixel]):
            break
        if pixel not in candidate_set:
            candidate_list.append(pixel)
            candidate_set.add(pixel)
            if len(candidate_list) == pool_size:
                break

    if len(candidate_list) < pool_size:
        for value in rng.permutation(available_pixels):
            pixel = int(value)
            if pixel not in candidate_set:
                candidate_list.append(pixel)
                candidate_set.add(pixel)
                if len(candidate_list) == pool_size:
                    break

    candidate_pool = np.asarray(sorted(candidate_list), dtype=np.int64)
    prior = elite_rate[candidate_pool].astype(np.float64)
    original_set = set(int(value) for value in np.asarray(original_columns).reshape(-1))
    for index, pixel in enumerate(candidate_pool):
        if int(pixel) in original_set:
            prior[index] *= original_prior_weight
    prior = np.maximum(prior, 1e-9)
    return candidate_pool, prior / prior.sum(), n_elite


def _design_matrix(evaluations, candidate_lookup):
    """マスク列を候補座標に対応する0/1行列へ変換する。"""
    matrix = np.zeros((len(evaluations), len(candidate_lookup)), dtype=np.float64)
    for row, item in enumerate(evaluations):
        for pixel in item.columns:
            column = candidate_lookup.get(pixel)
            if column is not None:
                matrix[row, column] = 1.0
    return matrix


def _mutate_mask(rng, base_columns, candidate_pool, weights, input_nodes):
    """既知の高精度マスクから一部座標を入れ替える。"""
    n_swaps = max(1, input_nodes // 5)
    base = np.asarray(base_columns, dtype=np.int64)
    keep = np.delete(base, rng.choice(len(base), size=n_swaps, replace=False))
    available_mask = ~np.isin(candidate_pool, keep)
    additions = rng.choice(
        candidate_pool[available_mask],
        size=n_swaps,
        replace=False,
        p=(weights[available_mask] / weights[available_mask].sum()),
    )
    return tuple(sorted(int(value) for value in np.concatenate([keep, additions])))


def _proposal_masks(
    rng,
    candidate_pool,
    prior_weights,
    input_nodes,
    n_proposals,
    evaluated_keys,
    best_columns,
):
    """頻度事前による全体探索と最良マスク近傍探索を混ぜて候補を作る。"""
    proposals = []
    proposal_set = set()
    attempts = 0
    max_attempts = n_proposals * 50
    while len(proposals) < n_proposals and attempts < max_attempts:
        attempts += 1
        if best_columns is not None and attempts % 2 == 0:
            key = _mutate_mask(
                rng, best_columns, candidate_pool, prior_weights, input_nodes
            )
        else:
            key = _random_mask(rng, candidate_pool, input_nodes, prior_weights)
        if key not in evaluated_keys and key not in proposal_set:
            proposals.append(key)
            proposal_set.add(key)
    return proposals


def run_coordinate_bayesian_search(
    input_nodes,
    evaluator,
    coordinate_settings,
    original_columns=(),
):
    """頻度事前とBayesianRidge-UCBで固定数ピクセルの座標を探索する。

    Args:
        input_nodes (int): 固定するMLP入力ピクセル数。
        evaluator: :mod:`~modules_basic.mask_evaluators` の評価器。マスクを
            検証精度へ写す方法（TP固定かTP共同学習か）はここで決まる。
        coordinate_settings (CoordinateSearchSettings): 候補数・試行数・獲得関数。
        original_columns (array_like): 通常学習で使われていた座標。候補プールへ
            優先的に入れ、事前重みを上げる。

    Returns:
        CoordinateSearchResult: 最良マスクと探索統計。
    """
    if config.MODE != "sim":
        raise RuntimeError("ピクセル座標最適化はsimモード専用です")
    try:
        from sklearn.linear_model import BayesianRidge
    except ImportError as exc:
        raise RuntimeError("座標最適化にはscikit-learnが必要です") from exc

    available_pixels = evaluator.available_pixels
    coordinate_settings.validate(available_pixels, input_nodes)
    search_started = time.perf_counter()
    rng = np.random.default_rng(coordinate_settings.random_seed)
    cache = {}
    frequency_evaluations = []
    full_pool = np.arange(available_pixels, dtype=np.int64)

    print(
        f"[COORD] 座標探索開始: N_in={input_nodes}, "
        f"frequency={coordinate_settings.frequency_masks}, "
        f"BO={coordinate_settings.bo_initial_masks}+{coordinate_settings.bo_trials}"
    )
    for index in range(coordinate_settings.frequency_masks):
        columns = _random_mask(rng, full_pool, input_nodes)
        frequency_evaluations.append(_evaluate_mask(
            columns,
            evaluator,
            coordinate_settings.model_seed,
            cache,
            f"Frequency {index + 1}/{coordinate_settings.frequency_masks}",
        ))

    candidate_pool, frequency_prior, n_elite = _build_frequency_prior(
        frequency_evaluations,
        available_pixels,
        coordinate_settings.candidate_pool_size,
        coordinate_settings.elite_fraction,
        original_columns,
        coordinate_settings.original_prior_weight,
        rng,
    )
    uniform = np.full(len(candidate_pool), 1.0 / len(candidate_pool))
    prior_weights = (
        coordinate_settings.prior_mix * frequency_prior
        + (1.0 - coordinate_settings.prior_mix) * uniform
    )
    prior_weights /= prior_weights.sum()
    print(
        f"[COORD] 上位{n_elite}マスクの頻度から候補座標を"
        f"{len(candidate_pool)}画素に絞りました"
    )

    candidate_evaluations = []
    for index in range(coordinate_settings.bo_initial_masks):
        columns = _random_mask(rng, candidate_pool, input_nodes, prior_weights)
        candidate_evaluations.append(_evaluate_mask(
            columns,
            evaluator,
            coordinate_settings.model_seed,
            cache,
            f"BO initial {index + 1}/{coordinate_settings.bo_initial_masks}",
        ))

    candidate_lookup = {int(pixel): index for index, pixel in enumerate(candidate_pool)}
    all_evaluations = list(cache.values())
    for iteration in range(coordinate_settings.bo_trials):
        model = BayesianRidge()
        x_train = _design_matrix(all_evaluations, candidate_lookup)
        y_train = np.asarray(
            [item.validation_accuracy for item in all_evaluations], dtype=np.float64
        )
        model.fit(x_train, y_train)

        best = max(candidate_evaluations, key=lambda item: item.validation_accuracy)
        proposals = _proposal_masks(
            rng,
            candidate_pool,
            prior_weights,
            input_nodes,
            coordinate_settings.proposal_pool_size,
            set(cache),
            best.columns,
        )
        if not proposals:
            raise RuntimeError("未評価の座標マスクを生成できませんでした")
        proposal_items = [MaskEvaluation(columns, 0.0) for columns in proposals]
        x_proposals = _design_matrix(proposal_items, candidate_lookup)
        predicted_mean, predicted_std = model.predict(x_proposals, return_std=True)
        acquisition = predicted_mean + coordinate_settings.ucb_beta * predicted_std
        selected = proposals[int(np.argmax(acquisition))]
        evaluation = _evaluate_mask(
            selected,
            evaluator,
            coordinate_settings.model_seed,
            cache,
            f"BO {iteration + 1}/{coordinate_settings.bo_trials}",
        )
        candidate_evaluations.append(evaluation)
        all_evaluations = list(cache.values())

    best = max(candidate_evaluations, key=lambda item: item.validation_accuracy)
    print(
        f"[COORD] 座標探索完了: val={best.validation_accuracy * 100:.2f}%  "
        f"評価マスク数={len(cache)}  "
        f"time={time.perf_counter() - search_started:.1f}s"
    )
    return CoordinateSearchResult(
        columns=torch.tensor(best.columns, dtype=torch.long),
        validation_accuracy=best.validation_accuracy,
        n_evaluations=len(cache),
        candidate_pool=torch.tensor(candidate_pool, dtype=torch.long),
    )


def evaluate_fixed_mask(columns, evaluator, pixel_settings: PixelSearchSettings):
    """探索済み固定座標を複数シードで学習し直し、最終テストする。

    Args:
        columns: 探索が選んだCCD画素インデックス。
        evaluator: :mod:`~modules_basic.mask_evaluators` の評価器。
        pixel_settings (PixelSearchSettings): ``mask_seeds`` を使う。

    Returns:
        FixedMaskEvaluation: 検証・テスト精度の平均と標準偏差。
    """
    columns = torch.as_tensor(columns, dtype=torch.long)
    validation_accuracies = []
    test_accuracies = []
    for seed in pixel_settings.mask_seeds:
        validation_accuracy, test_accuracy = evaluator.evaluate_with_test(
            columns, seed, label=f"final seed={seed}"
        )
        validation_accuracies.append(validation_accuracy)
        test_accuracies.append(test_accuracy)
        print(
            f"[COORD/FINAL] seed={seed}: val={validation_accuracy * 100:.2f}%  "
            f"test={test_accuracy * 100:.2f}%{evaluator.progress_note()}"
        )

    return FixedMaskEvaluation(
        mean_validation_accuracy=float(np.mean(validation_accuracies)),
        std_validation_accuracy=float(np.std(validation_accuracies)),
        mean_test_accuracy=float(np.mean(test_accuracies)),
        std_test_accuracy=float(np.std(test_accuracies)),
        validation_accuracies=tuple(float(value) for value in validation_accuracies),
        test_accuracies=tuple(float(value) for value in test_accuracies),
    )
