r"""c-SPSA による学習ループ。

1バッチの処理の流れ
-------------------
1. 現在の位相 ``W`` でカメラ強度 :math:`I^0` を撮影し、損失 :math:`L^0` を計算する
2. クラスタをひとつ選び、その画素だけを :math:`c_k` だけ摂動した位相で
   強度 :math:`I^+` を撮影し、損失 :math:`L^+` を計算する
3. 片側差分 :math:`(L^+ - L^0)/c_k` から勾配を推定し、
   モメンタム付きで ``W`` を更新する
4. :math:`I^0` を入力としてMLP分類器も1ステップ学習する

分類器は学習開始前にランダムな選択ピクセルとともに用意するため、
全エポックで同じ分類方式（選択ピクセル → MLP分類器）を使う。

勾配が流れる範囲
----------------
.. code-block:: text

    W ┄┄(勾配は流れない: SPSAで推定)┄┄> 光学系 ──> intensity_0
                                                      │ detach()
                                                      ↓
                                              gather_pixels
                                                      │ 勾配が流れる
                                                      ↓
                                                MLPClassifier ──> CE Loss

* :math:`L^0` / :math:`L^+` は ``torch.no_grad()`` 下で計算される
* 分類器の更新では ``intensity_0.detach()`` を使い、光学系より手前へ
  勾配が伝播しないようにしている
* ``W`` の更新は純粋なテンソル演算であり autograd を経由しない

同一バッチの **同じ測定結果** :math:`I^0` を2つの最適化が共有するため、
追加の測定なしに両方を同時に学習できる。

.. note::
   分類器と ``W`` が同時に動くため、``W`` から見ると損失関数が毎ステップ
   変化する（非定常な目的関数）。これは収束を不安定にしうるが、
   分類器の学習率が小さいため実用上は問題になりにくい。

撮影回数
--------
1バッチあたり2回撮影する（:math:`L^0` と :math:`L^+`）。
したがって ``call_count`` は1バッチにつき ``2 × B`` 増える。

途中経過の保存と再開
--------------------
:meth:`Trainer.run` に ``checkpoint_path`` を渡すと、エポックが終わるたびに
位相・モメンタム・分類器・Adam・クラスタ選択の記録・学習曲線・乱数の状態を
保存し、ファイルが既にあればその続きから学習する。実機では1回の学習に
数時間かかるため、途中で止まっても失うのを最大1エポックにする。
乱数の状態まで戻すので、simでは止めずに学習した場合と同じ結果になる。
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from . import config, visualize
from .classifier import MLPClassifier, gather_pixels
from .clustering import ClusterScheduler, build_clusters, cluster_partition_id
from .datasets import make_subset
from .initial_tp_selection import initial_phase
from .optics import quantize_phase
from .pixel_selection import select_random_pixels
from .spsa import cluster_perturbation, gain_sequences

#: ``initial_phase_seed`` を省略したことを示す目印（``None`` は「シードなし」の意味で使う）。
_FROM_CONFIG = object()


def _rng_state():
    """学習が使う全乱数（Python・NumPy・PyTorch CPU/CUDA）の状態を取り出す。"""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state):
    """:func:`_rng_state` で取り出した状態に戻す。"""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class Trainer:
    """c-SPSA による位相最適化とMLP分類器の学習を統括する。

    Args:
        optical (~modules_basic.optics.OpticalSystem): 光学系。測定の唯一の窓口。
        train_dataset: MNIST 訓練セット。
        train_index_map (dict[int, list[int]]): クラス別インデックス。
        class_pixels (list[torch.Tensor], optional): MLP入力に使うCCD画素。
            ``None`` なら :func:`~modules_basic.pixel_selection.select_random_pixels`
            が config に従って選ぶ。ピクセル最適化のように呼び出し側が座標を
            決めている場合に渡す。
        clusters (list[list[int]], optional): 計算済みのクラスタ分割。``None``
            なら初期位相から KMeans で作る。初期TPが同じなら分割も同じになるため、
            多数の候補を順に学習する探索では計算結果を渡して再利用できる。
        hidden_dims (tuple[int, ...], optional): MLPの隠れ層。``None`` で config の値。
        dropout (float, optional): MLPのDropout率。``None`` で config の値。
        train_size_per_class (int, optional): 1エポック・1クラスあたりの訓練枚数。
            ``None`` で :data:`~modules_basic.config.TRAIN_SIZE_PER_CLASS`。
        batch_size (int, optional): ミニバッチサイズ。``None`` で
            :data:`~modules_basic.config.BATCH_SIZE`。
        initial_phase_seed (int or None, optional): 初期TPのシード。省略すると
            :data:`~modules_basic.config.INITIAL_PHASE_SEED`。``None`` を渡すと
            実行ごとに異なる初期TPになる。試行ごとに初期TPを変える探索・比較で使う。
        save_figures (bool): ``False`` なら選択ピクセル図を保存しない。
            候補ごとに図を残さないための指定。
        verbose (bool): ``False`` なら進捗表示とプログレスバーを出さない。

    Attributes:
        W (torch.Tensor): **最適化対象** の SLM 位相 ``(SLM_SIZE, SLM_SIZE)``。
            :math:`[0, 2\\pi)` の一様乱数で初期化される。
            :data:`~modules_basic.config.INITIAL_PHASE_SEED` が同じなら再現可能。
        velocity (torch.Tensor): モメンタム項。``W`` と同형状、0で初期化。
        clusters (list[list[int]]): クラスタ分割。学習中に再構築されない。
        scheduler (~modules_basic.clustering.ClusterScheduler): クラスタ選択器。
        class_pixels (list[torch.Tensor]): MLP入力として選択されたピクセル。
        classifier (~modules_basic.classifier.MLPClassifier): MLP分類器。
        loss_log (list[float]): **バッチごと** の損失。
        accuracy_log (list[float]): **バッチ時点** での累積訓練精度 [%]。
        epoch_accuracy_log (list[float]): **エポックごと** の訓練精度 [%]。
        best_accuracy (float): エポック単位の訓練精度の最大値。
        step (int): 累積ステップ数。エポックを跨いで連続。
        resumed_from_epoch (int or None): 途中経過から再開したとき、再開時点で
            済んでいたエポック数。最初から学習したなら ``None``。

    Warning:
        :attr:`best_accuracy` は **訓練精度** の最大値でありテスト精度ではない。
        また、最良時点の ``W`` を保存する仕組みは無く、最終的に保存されるのは
        最後のエポック終了時点の ``W`` である。
    """

    def __init__(self, optical, train_dataset, train_index_map, *,
                 class_pixels=None, clusters=None, hidden_dims=None, dropout=None,
                 train_size_per_class=None, batch_size=None,
                 initial_phase_seed=_FROM_CONFIG,
                 save_figures=True, verbose=True):
        self.optical = optical
        self.verbose = verbose
        self.train_size_per_class = (
            config.TRAIN_SIZE_PER_CLASS if train_size_per_class is None
            else train_size_per_class
        )
        self.batch_size = config.BATCH_SIZE if batch_size is None else batch_size
        self.train_dataset = train_dataset
        self.train_index_map = train_index_map

        # 最適化対象: SLMに足し込む位相パターン（0〜2πで初期化）。
        # 専用Generatorを使い、MLPやピクセル選択の乱数から独立させる。
        # 同じシードでもCPUとGPUでは乱数列が違うため、常にCPUで作ってから移す。
        # こうするとGPU機で回しても初期TPとクラスタ分割がCPU機と一致する。
        # 学習前に初期TPで画素を選ぶ方式（initial_tp_selection）と同じ初期TPに
        # なるよう、作り方は initial_phase の1か所にまとめている。
        phase_seed = (
            getattr(config, "INITIAL_PHASE_SEED", None)
            if initial_phase_seed is _FROM_CONFIG else initial_phase_seed
        )
        self.W = initial_phase(phase_seed)
        self.initial_phase_seed = phase_seed
        self._log(f"[TRAIN] 初期TPシード: {phase_seed}")
        self.velocity = torch.zeros_like(self.W)

        # c-SPSA用のクラスタ分割とスケジューラ。
        # 初期TPが同じなら分割も同じになるため、多数の候補を順番に学習する
        # 探索では計算済みの分割を渡して KMeans の再計算を省ける。
        self.clusters = build_clusters(self.W) if clusters is None else clusters
        self.cluster_partition_id = cluster_partition_id(
            self.clusters, config.SLM_SIZE * config.SLM_SIZE
        )
        self.scheduler = ClusterScheduler()
        self._log(f"[TRAIN] クラスタ分割完了: サイズ = {[len(c) for c in self.clusters]}")
        self._log(f"[TRAIN] クラスタ分割ID: {self.cluster_partition_id}")

        # 分類器は学習開始前に用意する。
        # CCDを均等分割して領域平均を取る方式は、8192画素もの平均で
        # 画像ごとの差が消え、光学系固有の固定バイアスだけが残るため使わない
        # （実機では全画像が同じクラスに判定され、精度がちょうど50%に張り付く）。
        if class_pixels is None:
            self._log("[PIXEL] 学習開始前にMLP入力ピクセルを割り当てます")
            self.class_pixels, n_inputs = select_random_pixels(
                seed=getattr(config, "PIXEL_SELECTION_SEED", None)
            )
        else:
            # 探索側が決めた座標をそのまま使う。候補ごとに図を残さないため、
            # select_random_pixels の乱数も消費しない。
            self.class_pixels = list(class_pixels)
            n_inputs = sum(len(pixels) for pixels in self.class_pixels)
        if save_figures:
            visualize.save_pixel_selection(self.class_pixels)
        self.classifier = MLPClassifier(
            n_inputs, hidden_dims=hidden_dims, dropout=dropout
        ).to(config.DEVICE)
        self.classifier_optim = torch.optim.Adam(
            self.classifier.parameters(), lr=config.CLASSIFIER_LR)
        architecture = [n_inputs, *self.classifier.hidden_dims, config.NUM_CLASSES]
        n_parameters = sum(p.numel() for p in self.classifier.parameters())
        self._log(f"[PIXEL] MLP分類器を作成: "
                  f"{' → '.join(map(str, architecture))}  "
                  f"Dropout={self.classifier.dropout}  パラメータ数={n_parameters}")

        self.criterion = nn.CrossEntropyLoss()

        # ログ
        self.loss_log = []
        self.accuracy_log = []
        self.epoch_accuracy_log = []
        self.best_accuracy = 0.0
        self.step = 0
        self.resumed_from_epoch = None

    def _log(self, message):
        """``verbose`` が有効なときだけ進捗を表示する。

        候補マスクごとに学習を繰り返す探索では、1候補あたり十数行の出力が
        数十〜数百回積み上がってログが読めなくなるため、呼び出し側から
        抑制できるようにしている。
        """
        if self.verbose:
            print(message)

    # ---------------------------------------------------------
    # 公開API
    # ---------------------------------------------------------

    def run(self, epochs, checkpoint_path=None, on_epoch_end=None):
        """指定エポック数の学習を実行する。

        Args:
            epochs (int): 学習エポック数。エポック番号は1始まり。
            checkpoint_path (pathlib.Path, optional): 途中経過の保存先。渡すと
                エポックが終わるたびに保存し、ファイルが既にあればその続きから学習する。
            on_epoch_end (Callable[[int, Trainer], None], optional): エポックが
                終わるたびに ``on_epoch_end(epoch, trainer)`` を呼ぶ（途中経過の
                保存より前）。エポックごとの検証精度を測るのに使う。途中経過から
                再開したときは、済んでいたエポックについては呼ばれない。

        Note:
            ``on_epoch_end`` の中で学習の乱数を消費すると、呼ばない場合と結果が
            変わる。:meth:`predict` は Dropout を切って撮影するだけなので、
            simでは乱数を消費しない。

        Raises:
            RuntimeError: 保存済みの途中経過が今の学習と条件（初期TP・座標・
                エポック数など）の違うものだったとき。
        """
        first_epoch = 1
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            first_epoch = self._load_checkpoint(checkpoint_path, epochs) + 1
        for epoch in range(first_epoch, epochs + 1):
            self._run_epoch(epoch)
            if on_epoch_end is not None:
                on_epoch_end(epoch, self)
            if checkpoint_path is not None:
                self._save_checkpoint(checkpoint_path, epoch, epochs)

    def predict(self, images):
        """学習済みの位相と分類器で予測ラベルを返す。

        摂動は加えず、学習後の ``W`` と分類器をそのまま使う。

        Args:
            images (torch.Tensor): ``(N, 1, SLM_SIZE, SLM_SIZE)``。

        Returns:
            torch.Tensor: 予測クラス ``(N,)``、dtype ``int64``。

        Warning:
            全テスト画像を **1バッチで一括撮影** する。実機では大きなバッチを
            MATLAB へ送ることになり、タイムアウトは ``max(60, N × 0.5)`` 秒。
            メモリや MATLAB 側の制約次第では分割が必要になりうる。
        """
        predictions, _ = self.predict_with_intensity(images)
        return predictions

    def predict_with_intensity(self, images):
        """予測ラベルと、その判定に使用したCCD強度画像を返す。

        学習後のMNIST位相とSLM位相 ``W`` を光学系へ1回だけ入力し、得られた
        強度を分類と可視化で共有する。実機でも可視化のための追加撮影は行わない。

        Args:
            images (torch.Tensor): ``(N, 1, SLM_SIZE, SLM_SIZE)``。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 予測クラス ``(N,)`` と、モデルが
            実際に使用した正規化後CCD強度 ``(N, CCD_SIZE, CCD_SIZE)``。
        """
        was_training = self.classifier.training
        self.classifier.eval()
        try:
            with torch.no_grad():
                intensity = self._capture(images)
                logits = self._classify(intensity)
        finally:
            self.classifier.train(was_training)
        return logits.argmax(dim=1), intensity

    # ---------------------------------------------------------
    # 途中経過の保存と再開
    # ---------------------------------------------------------

    def _checkpoint_identity(self, epochs):
        """途中経過と今の学習が同じものかを確かめるための条件。"""
        return {
            "mode": config.MODE,
            "epochs": epochs,
            "initial_phase_seed": self.initial_phase_seed,
            "cluster_partition_id": self.cluster_partition_id,
            "class_pixels": [pixels.detach().cpu().tolist() for pixels in self.class_pixels],
            "train_size_per_class": self.train_size_per_class,
            "batch_size": self.batch_size,
        }

    def _save_checkpoint(self, checkpoint_path, epoch, epochs):
        """``epoch`` まで済んだ状態を保存する。

        一時ファイルへ書いてディスクへの書き込みを済ませてから置き換えるので、
        保存の途中で止まっても前回の途中経過は壊れない。
        """
        state = {
            "identity": self._checkpoint_identity(epochs),
            "epochs_completed": epoch,
            "W": self.W.detach().cpu(),
            "velocity": self.velocity.detach().cpu(),
            "scheduler": {"total_loss": self.scheduler.total_loss.copy(),
                          "count": self.scheduler.count.copy()},
            "classifier": self.classifier.state_dict(),
            "classifier_optim": self.classifier_optim.state_dict(),
            "loss_log": list(self.loss_log),
            "accuracy_log": list(self.accuracy_log),
            "epoch_accuracy_log": list(self.epoch_accuracy_log),
            "best_accuracy": self.best_accuracy,
            "step": self.step,
            "rng": _rng_state(),
        }
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        self._log(f"[TRAIN] 途中経過を保存しました: {epoch}/{epochs}エポック済み")

    def _load_checkpoint(self, checkpoint_path, epochs):
        """保存した途中経過に戻し、済んでいたエポック数を返す。"""
        # 乱数の状態はCPUのテンソルで戻す必要があるため、まずCPUへ読み込む。
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        saved = state["identity"]
        current = self._checkpoint_identity(epochs)
        differences = sorted(key for key in set(saved) | set(current)
                             if saved.get(key) != current.get(key))
        if differences:
            raise RuntimeError(
                f"途中経過 {checkpoint_path} は今の学習と条件が違うため再開できません: "
                + ", ".join(differences))

        self.W = state["W"].to(config.DEVICE)
        self.velocity = state["velocity"].to(config.DEVICE)
        self.scheduler.total_loss = state["scheduler"]["total_loss"]
        self.scheduler.count = state["scheduler"]["count"]
        self.classifier.load_state_dict(state["classifier"])
        self.classifier_optim.load_state_dict(state["classifier_optim"])
        self.loss_log = list(state["loss_log"])
        self.accuracy_log = list(state["accuracy_log"])
        # この項目を足す前に保存した途中経過には無い。
        self.epoch_accuracy_log = list(state.get("epoch_accuracy_log", []))
        self.best_accuracy = state["best_accuracy"]
        self.step = state["step"]
        _set_rng_state(state["rng"])

        completed = state["epochs_completed"]
        self.resumed_from_epoch = completed
        print(f"[TRAIN] 途中経過から再開します: {completed}/{epochs}エポック済み "
              f"（{checkpoint_path}）")
        return completed

    # ---------------------------------------------------------
    # 学習の内部処理
    # ---------------------------------------------------------

    def _run_epoch(self, epoch):
        """1エポック分の学習を行う。

        毎エポック ``shuffle=True`` で訓練データを引き直すため、
        エポックごとに異なるサンプルになる。さらに
        ``DataLoader(shuffle=True)`` でバッチ内のクラス順序も混ぜる。

        Args:
            epoch (int): エポック番号（1始まり）。ログ表示に使う。

        Note:
            プログレスバーには平均損失・累積訓練精度に加え、
            実機での実験コスト指標として撮影累計枚数 (``shots``) を表示する。
        """
        images, labels = make_subset(
            self.train_dataset, self.train_index_map,
            self.train_size_per_class, shuffle=True,
        )
        loader = DataLoader(TensorDataset(images, labels),
                            batch_size=self.batch_size, shuffle=True)

        self._log(f"\n[TRAIN] Epoch {epoch}: {len(labels)}枚を再サンプリング")

        n_correct = 0
        n_seen = 0
        loss_sum = 0.0

        progress = tqdm(loader, desc=f"Epoch {epoch}") if self.verbose else loader
        for batch_idx, (batch_images, batch_labels) in enumerate(progress):
            accuracy_so_far = 100 * n_correct / max(n_seen, 1)
            loss, correct = self._train_batch(batch_images, batch_labels,
                                              accuracy_so_far)

            n_correct += correct
            n_seen += len(batch_labels)
            loss_sum += loss
            self.loss_log.append(loss)
            self.accuracy_log.append(100 * n_correct / n_seen)

            if self.verbose:
                progress.set_postfix({
                    "loss": f"{loss_sum / (batch_idx + 1):.4f}",
                    "acc": f"{100 * n_correct / n_seen:.1f}%",
                    "shots": self.optical.call_count,  # カメラ撮影の累計枚数
                })

        epoch_accuracy = 100 * n_correct / n_seen
        self._log(f"[TRAIN] Epoch {epoch} 終了: loss={loss_sum / len(loader):.4f}  "
                  f"acc={epoch_accuracy:.2f}%  撮影累計={self.optical.call_count}枚")

        self.epoch_accuracy_log.append(epoch_accuracy)
        if epoch_accuracy > self.best_accuracy:
            self.best_accuracy = epoch_accuracy

    def _train_batch(self, images, labels, accuracy_so_far):
        """1バッチ分の c-SPSA 更新と分類器更新を行う。

        更新式の詳細は :mod:`~modules_basic.spsa` を参照。

        Args:
            images (torch.Tensor): バッチ画像 ``(B, 1, SLM_SIZE, SLM_SIZE)``。
            labels (torch.Tensor): 正解ラベル ``(B,)``。
            accuracy_so_far (float): このバッチより **前** までの累積訓練精度 [%]。
                :meth:`ClusterScheduler.pick
                <modules_basic.clustering.ClusterScheduler.pick>` の
                ウォームアップ判定に使う。

        Returns:
            tuple[float, int]: ``(このバッチの損失, 正解数)``

        Note:
            精度・損失のログは常に **摂動前** の状態 (:math:`L^0`) に基づく。
            摂動後の :math:`L^+` は勾配推定にのみ使われ、記録されない。
        """
        ak, ck = gain_sequences(self.step)
        cluster_id = self.scheduler.pick(accuracy_so_far)

        # c-SPSAの2点比較ではBatchNormの統計とDropoutを固定する。
        # 分類器の状態・乱数が L+ - L0 に混ざると、光学位相の勾配推定が汚れる。
        self.classifier.eval()

        # --- (1) 現在の位相での損失 L0 ---
        intensity_0 = self._capture(images)
        with torch.no_grad():
            logits_0 = self._classify(intensity_0)
            loss_0 = self.criterion(logits_0, labels)

        # --- (2) クラスタを摂動した位相での損失 L+ ---
        delta = cluster_perturbation(self.W.shape, self.clusters[cluster_id], config.DEVICE)
        intensity_plus = self._capture(images, phase_offset=ck * delta)
        with torch.no_grad():
            loss_plus = self.criterion(self._classify(intensity_plus), labels)

        # --- (3) 片側差分による勾配推定と位相更新 ---
        gradient = (loss_plus - loss_0) / ck * delta
        if config.GRAD_CLIP is not None:
            gradient = gradient.clamp(-config.GRAD_CLIP, config.GRAD_CLIP)

        self.velocity = config.MOMENTUM * self.velocity - ak * gradient
        self.W = self.W + self.velocity

        self.scheduler.report(cluster_id, loss_0.item())

        # --- (4) MLP分類器の更新 ---
        self.classifier.train()
        self.classifier_optim.zero_grad()
        features = gather_pixels(intensity_0.detach(), self.class_pixels)
        self.criterion(self.classifier(features), labels).backward()
        self.classifier_optim.step()

        self.step += 1
        n_correct = (logits_0.argmax(dim=1) == labels).sum().item()
        return loss_0.item(), n_correct

    def _capture(self, images, phase_offset=None):
        """画像位相 + SLM位相（+ 摂動）を SLM に表示し、カメラ強度を取得する。

        Args:
            images (torch.Tensor): MNIST 位相 ``(B, 1, SLM_SIZE, SLM_SIZE)``。
            phase_offset (torch.Tensor, optional): 摂動 ``ck * delta``
                ``(SLM_SIZE, SLM_SIZE)``。``None`` なら摂動なし。

        Returns:
            torch.Tensor: カメラ強度 ``(B, CCD_SIZE, CCD_SIZE)``。

        Note:
            摂動は :func:`~modules_basic.optics.quantize_phase` の **前** に
            ``W`` へ加算されるため、摂動後の位相も256階調に丸められる。

            ``(B,H,W) + (H,W) → (B,H,W)`` のブロードキャストにより、
            同一の SLM 位相がバッチ全画像に適用される（実機の物理構成と一致）。
        """
        w = self.W if phase_offset is None else self.W + phase_offset
        phi = images.squeeze(1) + quantize_phase(w)
        return self.optical.capture(phi)

    def _classify(self, intensity):
        """カメラ強度からクラスロジットを得る。

        Args:
            intensity (torch.Tensor): ``(B, CCD_SIZE, CCD_SIZE)``。

        Returns:
            torch.Tensor: ロジット ``(B, NUM_CLASSES)``。
        """
        return self.classifier(gather_pixels(intensity, self.class_pixels))
