"""候補ピクセルマスクを検証精度へ写す2種類の評価器。

ピクセル数探索（:mod:`~modules_basic.pixel_optimization`）と座標探索
（:mod:`~modules_basic.coordinate_optimization`）は、どちらも「CCD画素の
部分集合 → 検証精度」という写像を何百回も呼ぶ。その写像の中身だけを
差し替えられるように、探索アルゴリズムから評価方法を分離したのがこのモジュール。

==================================== =========================================
評価器                               TPの扱い
==================================== =========================================
:class:`CachedFeatureEvaluator`      学習済みTPで一度だけ撮影し、以降は
                                     特徴プールの列を抜き出すだけ（TP固定）
:class:`JointTpEvaluator`            候補ごとにc-SPSAでTPとMLPを学習し直す
                                     （TP非固定）
==================================== =========================================

どちらを選ぶかで比較の意味と計算量が大きく変わる。

TP固定（:class:`CachedFeatureEvaluator`）
-----------------------------------------
全候補がまったく同じ光学条件を共有するため、精度差はマスクの違いだけに
由来する。撮影は探索全体で1回で済む。一方で、選ばれた座標は「そのTPに対して
良い座標」であり、TPを学習し直したときに最適である保証はない。

TP非固定（:class:`JointTpEvaluator`）
-------------------------------------
候補ごとに :class:`~modules_basic.trainer.Trainer` を作り、
``basic_cspsa.py`` 1回分と同じc-SPSA学習を行う。初期TPと学習の乱数は試行
（:class:`~modules_basic.trials.Trial`）で決まり、同じ試行なら全候補で共通なので、
クラスタ分割も一致する。候補間の差はマスクと、そのマスクが生む損失を通じた
c-SPSAの軌跡だけになる（旧来の入口 :meth:`JointTpEvaluator.evaluate` は
:data:`~modules_basic.config.INITIAL_PHASE_SEED` の初期TPを使う）。

.. warning::
   1候補あたりの撮影枚数は ``2 × 訓練枚数 × エポック数 + 検証枚数`` になる。
   さらに、TPの学習自体が確率的であるため候補の評価値にはc-SPSAの学習ばらつきが
   そのまま乗る。実測では同一条件・同一座標でもテスト精度の標準偏差が
   約0.57ポイントあり、これは最適化座標とランダム座標の差（sim で約1.0ポイント）
   と同じオーダーである。多数の候補から最大値を選ぶと、良い座標ではなく
   たまたま学習がうまくいった候補を拾いやすい。候補数を絞り、
   :data:`~modules_basic.config.PIXEL_JOINT_TP_MASK_SEEDS` を複数にして
   平均を取ることを検討する。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import config
from .classifier import MLPClassifier
from .pixel_optimization import (
    evaluate_candidate,
    seed_everything,
    train_candidate,
)
from .pixel_selection import split_into_class_groups
from .trainer import Trainer


@dataclass(frozen=True)
class TrialResult:
    """1つのマスクを1つの試行で学習した結果。

    Attributes:
        trial_index (int): 試行番号。
        validation_accuracy (float): 検証精度（0〜1）。
        test_accuracy (float or None): テスト精度（0〜1）。測っていなければ ``None``。
        cluster_partition_id (str): その試行の初期TPから作ったクラスタ分割の識別子。
        seconds (float): 学習と評価にかかった秒数。
        validation_curve (tuple[float, ...] or None): エポックごとの検証精度（0〜1）。
            ``track_validation=True`` のときだけ入る。
        train_curve (tuple[float, ...] or None): エポックごとの訓練精度（0〜1）。
            ``track_validation=True`` のときだけ入る。
        validation_class_accuracies (tuple[float, ...] or None): クラスごとの
            検証精度（0〜1）。:meth:`JointTpEvaluator.evaluate_trial` が入れる。
        test_class_accuracies (tuple[float, ...] or None): クラスごとのテスト精度
            （0〜1）。テストを測ったときだけ入る。
        final_phase (torch.Tensor or None): 学習後のTP（CPU上）。
            ``keep_final_phase=True`` のときだけ入る。
    """

    trial_index: int
    validation_accuracy: float
    test_accuracy: float | None
    cluster_partition_id: str
    seconds: float
    validation_curve: tuple | None = None
    train_curve: tuple | None = None
    validation_class_accuracies: tuple | None = None
    test_class_accuracies: tuple | None = None
    final_phase: torch.Tensor | None = field(default=None, repr=False, compare=False)


def _normalized_columns(columns):
    """マスクを昇順・重複なしのタプルへそろえる。"""
    if isinstance(columns, torch.Tensor):
        values = columns.detach().cpu().numpy()
    else:
        values = np.asarray(columns)
    return tuple(sorted(int(value) for value in np.asarray(values).reshape(-1)))


class CachedFeatureEvaluator:
    """学習済みTPを固定し、撮影済み特徴プールからマスクを評価する。

    :meth:`evaluate` は ``train_pool[:, columns]`` を切り出してMLPだけを
    学習し直す。光学系は一切呼ばれないため、1候補あたり数秒で終わる。

    Args:
        train_pool (torch.Tensor): 探索用学習特徴 ``(N, CCD_SIZE**2)``。
        train_labels (torch.Tensor): 対応するラベル。
        validation_pool (torch.Tensor): 検証特徴。
        validation_labels (torch.Tensor): 検証ラベル。
        test_pool (torch.Tensor): 探索に使わない最終テスト特徴。
        test_labels (torch.Tensor): 最終テストラベル。
        hidden_dims (tuple[int, ...]): MLPの隠れ層構成。
        dropout (float): MLPのDropout率。
        settings (~modules_basic.pixel_optimization.PixelSearchSettings):
            MLP学習の epoch・patience・バッチサイズ。
    """

    #: 候補ごとにTPを学習し直すかどうか。ログ表示と再現情報に使う。
    tp_trained_per_mask = False

    def __init__(self, train_pool, train_labels, validation_pool,
                 validation_labels, test_pool, test_labels, hidden_dims,
                 dropout, settings):
        available_pixels = train_pool.shape[1]
        if validation_pool.shape[1] != available_pixels:
            raise ValueError("学習特徴と検証特徴のCCD画素数が一致しません")
        if test_pool.shape[1] != available_pixels:
            raise ValueError("学習特徴とテスト特徴のCCD画素数が一致しません")

        self.train_pool = train_pool
        self.train_labels = train_labels
        self.validation_pool = validation_pool
        self.validation_labels = validation_labels
        self.test_pool = test_pool
        self.test_labels = test_labels
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.settings = settings

    @property
    def available_pixels(self):
        """評価対象にできるCCD画素数。"""
        return self.train_pool.shape[1]

    def describe(self):
        """ログ用に評価方法を1行で説明する。"""
        return (
            f"TP固定・特徴キャッシュ（学習{len(self.train_labels)}枚 / "
            f"検証{len(self.validation_labels)}枚 / "
            f"テスト{len(self.test_labels)}枚）"
        )

    def progress_note(self):
        """探索側のログへ付け足す進捗情報。この評価器では不要。"""
        return ""

    def _train(self, columns, seed):
        index = torch.tensor(columns, dtype=torch.long)
        return train_candidate(
            self.train_pool[:, index],
            self.train_labels,
            self.validation_pool[:, index],
            self.validation_labels,
            self.hidden_dims,
            self.dropout,
            self.settings.epochs,
            self.settings.early_stopping_patience,
            self.settings.batch_size,
            seed,
        )

    def evaluate(self, columns, seed, label=""):
        """マスクの検証精度（0～1）を返す。"""
        columns = _normalized_columns(columns)
        accuracy, _ = self._train(columns, seed)
        return float(accuracy)

    def evaluate_with_test(self, columns, seed, label=""):
        """検証精度と、探索未使用テストデータでの精度を返す。"""
        columns = _normalized_columns(columns)
        accuracy, best_state_dict = self._train(columns, seed)
        model = MLPClassifier(
            len(columns), hidden_dims=self.hidden_dims, dropout=self.dropout
        ).to(config.DEVICE)
        model.load_state_dict(best_state_dict)
        index = torch.tensor(columns, dtype=torch.long)
        test_accuracy = evaluate_candidate(
            model,
            self.test_pool[:, index],
            self.test_labels,
            batch_size=self.settings.batch_size,
        )
        return float(accuracy), float(test_accuracy)


@dataclass(frozen=True)
class JointTpSettings:
    """候補ごとにc-SPSA学習を行うときの学習条件。"""

    epochs: int
    train_size_per_class: int
    validation_size_per_class: int
    test_size_per_class: int
    batch_size: int
    eval_batch_size: int

    @classmethod
    def from_config(cls):
        """``PIXEL_JOINT_TP_*`` を :mod:`modules_basic.config` から読み込む。"""
        return cls(
            epochs=config.PIXEL_JOINT_TP_EPOCHS,
            train_size_per_class=config.PIXEL_JOINT_TP_TRAIN_SIZE_PER_CLASS,
            validation_size_per_class=config.PIXEL_JOINT_TP_VALIDATION_SIZE_PER_CLASS,
            test_size_per_class=config.PIXEL_JOINT_TP_TEST_SIZE_PER_CLASS,
            batch_size=config.PIXEL_JOINT_TP_BATCH_SIZE,
            eval_batch_size=config.PIXEL_JOINT_TP_EVAL_BATCH_SIZE,
        )

    def validate(self):
        """学習条件と再現性の前提を検査する。"""
        positive = (
            self.epochs,
            self.train_size_per_class,
            self.validation_size_per_class,
            self.test_size_per_class,
            self.eval_batch_size,
        )
        if any(value < 1 for value in positive):
            raise ValueError("TP共同学習モードの枚数・epoch・評価バッチは1以上にしてください")
        if self.batch_size < 2:
            raise ValueError("BatchNormを使うため batch_size は2以上にしてください")

        # 最後のミニバッチが1枚だけになると、学習モードのBatchNormが
        # 分散を計算できず実行時エラーになる。
        n_train = self.train_size_per_class * config.NUM_CLASSES
        if n_train % self.batch_size == 1:
            raise ValueError(
                "最後のミニバッチが1枚になる組み合わせです。"
                f"訓練枚数={n_train}, batch_size={self.batch_size}"
            )

        # 初期TPが実行ごとに変わると、候補間の比較が成立しない。
        if getattr(config, "INITIAL_PHASE_SEED", None) is None:
            raise ValueError(
                "TP共同学習モードでは INITIAL_PHASE_SEED を固定してください。"
                "None のままだと候補ごとに初期TPが変わり、精度差がマスクに"
                "由来するのか初期位相に由来するのか区別できません"
            )

    def shots_per_mask(self):
        """候補1つあたりの光学撮影枚数を返す。

        c-SPSAは1バッチにつき :math:`L^0` と :math:`L^+` の2回撮影するため、
        学習で ``2 × 訓練枚数 × エポック数`` 枚、検証で ``検証枚数`` 枚使う。
        """
        n_train = self.train_size_per_class * config.NUM_CLASSES
        n_validation = self.validation_size_per_class * config.NUM_CLASSES
        return 2 * n_train * self.epochs + n_validation


class JointTpEvaluator:
    """候補マスクごとにTPとMLPをc-SPSAで学習し直して評価する。

    評価の入口は2種類ある。

    * :meth:`evaluate_trial` — 試行（:class:`~modules_basic.trials.Trial`）ごとに
      初期TPと学習の乱数を変える。ピクセル数・座標の最適化はこちらを使う
    * :meth:`evaluate` / :meth:`evaluate_with_test` — 初期TPを
      :data:`~modules_basic.config.INITIAL_PHASE_SEED` に固定する従来の入口
      （``optimize_pixels.py --joint-tp`` のTPE探索が使う）

    クラスタ分割は初期TPから決まるので、初期TPシードごとに最初の1回だけ計算し、
    以降はその結果を再利用する（KMeansの再計算を省くだけで、結果は同じ）。

    Args:
        optical (~modules_basic.optics.OpticalSystem): 探索中ずっと開いたままの光学系。
        train_dataset: MNIST訓練セット。
        train_index_map (dict[int, list[int]]): クラス別インデックス（学習の母集団）。
        validation_images (torch.Tensor): 候補の良否を決める検証画像。
        validation_labels (torch.Tensor): 検証ラベル。
        test_images (torch.Tensor): 探索の判断に使わないテスト画像。
        test_labels (torch.Tensor): テストラベル。
        hidden_dims (tuple[int, ...]): MLPの隠れ層構成。
        dropout (float): MLPのDropout率。
        settings (JointTpSettings): 候補学習の条件。
        planned_evaluations (int, optional): 予定している学習回数。
            残り時間の見積もり表示だけに使う。
    """

    #: 候補ごとにTPを学習し直すかどうか。ログ表示と再現情報に使う。
    tp_trained_per_mask = True

    def __init__(self, optical, train_dataset, train_index_map,
                 validation_images, validation_labels, test_images, test_labels,
                 hidden_dims, dropout, settings, planned_evaluations=None):
        settings.validate()

        self.optical = optical
        self.train_dataset = train_dataset
        self.train_index_map = train_index_map
        self.validation_images = validation_images
        self.validation_labels = validation_labels
        self.test_images = test_images
        self.test_labels = test_labels
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.settings = settings
        self.planned_evaluations = planned_evaluations

        #: 初期TPシード → クラスタ分割。初期TPごとに最初の学習で確定する。
        self._clusters = {}
        #: 直近の学習で使ったクラスタ分割の識別子。
        self.cluster_partition_id = None

        self._completed = 0
        self._elapsed_total = 0.0

    @property
    def available_pixels(self):
        """評価対象にできるCCD画素数。"""
        return config.CCD_SIZE * config.CCD_SIZE

    def describe(self):
        """ログ用に評価方法を1行で説明する。"""
        return (
            f"TP非固定・候補ごとにc-SPSA学習"
            f"（{self.settings.epochs}epoch / "
            f"学習{self.settings.train_size_per_class * config.NUM_CLASSES}枚 / "
            f"検証{len(self.validation_labels)}枚 / "
            f"テスト{len(self.test_labels)}枚 / "
            f"1回{self.settings.shots_per_mask()}撮影）"
        )

    def progress_note(self):
        """完了数・1回あたり平均時間・残り時間の見積もりを返す。"""
        if self._completed == 0:
            return ""
        mean_seconds = self._elapsed_total / self._completed
        note = f"  [{self._completed}"
        if self.planned_evaluations:
            note += f"/{self.planned_evaluations}"
        note += f" 平均{mean_seconds:.0f}s"
        if self.planned_evaluations:
            remaining = max(self.planned_evaluations - self._completed, 0)
            note += f" 残り約{remaining * mean_seconds / 3600:.1f}h"
        return note + "]"

    def _train(self, columns, seed, phase_seed=None, on_epoch_end=None):
        """1つのマスクでTPとMLPをc-SPSA学習し、学習後のTrainerを返す。

        Args:
            columns: MLPへ入力するCCD画素。
            seed (int): 学習の乱数シード。
            phase_seed (int, optional): 初期TPのシード。省略すると
                :data:`~modules_basic.config.INITIAL_PHASE_SEED`。
            on_epoch_end (Callable, optional): :meth:`Trainer.run
                <modules_basic.trainer.Trainer.run>` へそのまま渡す。
        """
        if phase_seed is None:
            phase_seed = config.INITIAL_PHASE_SEED
        seed_everything(seed)
        trainer = Trainer(
            self.optical,
            self.train_dataset,
            self.train_index_map,
            class_pixels=split_into_class_groups(columns),
            clusters=self._clusters.get(phase_seed),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            train_size_per_class=self.settings.train_size_per_class,
            batch_size=self.settings.batch_size,
            initial_phase_seed=phase_seed,
            save_figures=False,
            verbose=False,
        )
        if phase_seed not in self._clusters:
            self._clusters[phase_seed] = trainer.clusters
            print(
                f"[JOINT] 初期TPシード={phase_seed}  "
                f"クラスタ分割ID: {trainer.cluster_partition_id}"
            )
        self.cluster_partition_id = trainer.cluster_partition_id
        trainer.run(self.settings.epochs, on_epoch_end=on_epoch_end)
        return trainer

    def _class_accuracies(self, trainer, images, labels):
        """学習後のTPと分類器で、分割撮影しながら全体とクラスごとの正解率を求める。

        画像はCPU上に置いたまま受け取り、撮影するバッチだけをデバイスへ送る。
        検証・テストセットを丸ごとGPUに載せずに済ませるため。

        Returns:
            tuple[float, tuple[float, ...]]: 全体の正解率と、クラスごとの正解率
            （画像が無いクラスは ``nan``）。どちらも0〜1。
        """
        correct = torch.zeros(config.NUM_CLASSES, dtype=torch.long)
        total = torch.zeros(config.NUM_CLASSES, dtype=torch.long)
        for start in range(0, len(labels), self.settings.eval_batch_size):
            stop = start + self.settings.eval_batch_size
            batch_images = images[start:stop].to(config.DEVICE)
            batch_labels = labels[start:stop].cpu()
            predictions = trainer.predict(batch_images).cpu()
            hits = predictions == batch_labels
            total += torch.bincount(batch_labels, minlength=config.NUM_CLASSES)
            correct += torch.bincount(batch_labels[hits], minlength=config.NUM_CLASSES)
        per_class = tuple(
            float(c) / float(t) if t > 0 else float("nan")
            for c, t in zip(correct.tolist(), total.tolist())
        )
        return float(correct.sum()) / len(labels), per_class

    def _accuracy(self, trainer, images, labels):
        """学習後のTPと分類器で、分割撮影しながら正解率（0〜1）を求める。"""
        return self._class_accuracies(trainer, images, labels)[0]

    def _run(self, columns, seed, phase_seed, with_test, track_validation=False):
        """学習して評価し、:class:`TrialResult` の中身（試行番号以外）を返す。

        ``track_validation`` なら、エポックが終わるたびに検証精度を測る。
        検証の撮影はsimでは決定的で、:meth:`Trainer.predict
        <modules_basic.trainer.Trainer.predict>` は Dropout を切るので、
        学習の乱数を消費せず、最終の精度は測らない場合と同じになる。
        """
        started = time.perf_counter()
        validation_curve = []
        on_epoch_end = None
        if track_validation:
            def on_epoch_end(epoch, trainer):
                validation_curve.append(self._accuracy(
                    trainer, self.validation_images, self.validation_labels))

        trainer = self._train(_normalized_columns(columns), seed, phase_seed,
                              on_epoch_end=on_epoch_end)
        validation_accuracy, validation_classes = self._class_accuracies(
            trainer, self.validation_images, self.validation_labels
        )
        test_accuracy = test_classes = None
        if with_test:
            test_accuracy, test_classes = self._class_accuracies(
                trainer, self.test_images, self.test_labels
            )
        elapsed = time.perf_counter() - started
        self._completed += 1
        self._elapsed_total += elapsed
        return {
            "validation_accuracy": float(validation_accuracy),
            "test_accuracy": test_accuracy,
            "cluster_partition_id": self.cluster_partition_id,
            "seconds": elapsed,
            "validation_curve": tuple(validation_curve) if track_validation else None,
            "train_curve": (tuple(a / 100 for a in trainer.epoch_accuracy_log)
                            if track_validation else None),
            "validation_class_accuracies": validation_classes,
            "test_class_accuracies": test_classes,
            "final_phase": trainer.W.detach().cpu(),
        }

    def evaluate_trial(self, columns, trial, *, with_test=False,
                       track_validation=False, keep_final_phase=False):
        """マスクを1つの試行（初期TPと学習の乱数）で学習し、精度を返す。

        Args:
            columns: MLPへ入力するCCD画素。
            trial (~modules_basic.trials.Trial): 使う試行。
            with_test (bool): ``True`` ならテスト精度も測る。
            track_validation (bool): ``True`` ならエポックごとに検証精度を測り、
                ``validation_curve`` と ``train_curve`` に入れる。検証の撮影が
                エポック数だけ増える。
            keep_final_phase (bool): ``True`` なら学習後のTPを ``final_phase`` に入れる。

        Returns:
            TrialResult: 検証精度、テスト精度、クラスタ分割ID、秒数など。
        """
        values = self._run(columns, trial.training_seed, trial.phase_seed, with_test,
                           track_validation=track_validation)
        if not keep_final_phase:
            values["final_phase"] = None
        return TrialResult(trial_index=trial.index, **values)

    def evaluate(self, columns, seed, label=""):
        """初期TPを固定したまま、マスクの検証精度（0～1）を返す。"""
        return self._run(columns, seed, None, with_test=False)["validation_accuracy"]

    def evaluate_with_test(self, columns, seed, label=""):
        """初期TPを固定したまま、検証精度とテスト精度を返す。"""
        values = self._run(columns, seed, None, with_test=True)
        return values["validation_accuracy"], values["test_accuracy"]
