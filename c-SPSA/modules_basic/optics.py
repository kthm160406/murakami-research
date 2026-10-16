"""光学系とのインターフェース。

SLM に表示する位相パターン ``phi`` ``(B, H, W)`` を受け取り、
カメラで観測される強度画像 ``(B, CCD_SIZE, CCD_SIZE)`` を返す。
実機とシミュレーションの差異をこのモジュールに閉じ込め、
上位（:mod:`~modules_basic.trainer`）からは同一の API に見えるようにしている。

モード別の動作
--------------
.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - 項目
     - ``"sim"``
     - ``"real"``
   * - 光伝搬
     - ``field @ TM.T``
     - 実際の光学系
   * - 強度
     - :math:`|output|^2`
     - カメラ実測値
   * - 1ショットの所要時間
     - ミリ秒オーダー
     - 実測 約1.3秒
   * - ノイズ
     - なし（決定論的）
     - ショット/熱ノイズ・振動
   * - 参照ディレクトリ
     - :data:`~modules_basic.config.TM_DIR`
     - :data:`~modules_basic.config.MATLAB_DIR`

MATLAB 側の実行環境要件
-----------------------
``"real"`` モードで必要な MATLAB ツールボックス。

.. list-table::
   :header-rows: 1
   :widths: 40 40 20

   * - ツールボックス
     - 用途
     - 必須性
   * - Image Acquisition Toolbox
     - ``videoinput`` / ``trigger``
     - 必須
   * - Image Processing Toolbox
     - ``imresize`` / ``fspecial``
     - 必須
   * - Parallel Computing Toolbox
     - ``gpuArray`` / ``gather``
     - 任意

``slm_camera_sync_realimag_phase4.m`` は GPU の有無を自動判定し、
Parallel Computing Toolbox が無い環境では同じ処理を CPU で実行する。
GPU で行っていたのは ROI 縮小の ``imresize`` のみなので、
CPU でも結果は同一で速度差もごく小さい。

参照光について
--------------
``slm_camera_sync_realimag_phase4.m`` は **干渉計測を行っていない**。
オフアクシス搬送波 ``carrier2d`` の使用、FFT によるサイドバンド抽出、
位相復元処理はいずれも存在しない。SLM には複素振幅の位相成分のみ
(``angle(img_complex_rsz)``) を表示し、カメラは散乱光の強度
:math:`|E|^2` を直接取得する。これは sim モデル
:math:`|field @ TM^T|^2` と整合している。

``matlab_init.m`` は今も ``carrier2d_global`` を計算して保存しているが、
現在の撮影関数はこれを参照しない（旧バージョンの名残）。

.. warning::
   参照光路が物理的に遮断されているかどうかはコードからは判断できない。
   ソフトウェアによるシャッター制御は実装されていないため、
   光学系側での確認が必要。
"""
import hashlib
import math
import time

import numpy as np
import torch

from . import config


def tm_paths():
    """実測TMの実部・虚部ファイルのパス（SLM_SIZE・CCD_SIZE がファイル名に入る）。"""
    n = config.SLM_SIZE
    return (
        config.TM_DIR / f"real_TM_Nslm{n}_Nccd{config.CCD_SIZE}.npy",
        config.TM_DIR / f"imag_TM_Nslm{n}_Nccd{config.CCD_SIZE}.npy",
    )


def measured_tm_id():
    """使う実測TMを識別する短い値。探索・比較の ``settings.json`` に記録する。

    ファイル名・大きさ・先頭と末尾の1MBから作るので、2GBを読まずに求まる。
    TMが無いと、ファイルが無いPCや再開のたびに別のランダムTMで学習してしまい、
    結果を混ぜても気づけない。そのため既定では止める。テストなどでランダムTMを
    使う場合は :data:`~modules_basic.config.ALLOW_RANDOM_TM` を ``True`` にする。

    Returns:
        str: 実測TMの識別子。ランダムTMを許可していてTMが無ければ ``"random"``。

    Raises:
        FileNotFoundError: 実測TMが無く、ランダムTMも許可されていないとき。
    """
    paths = tm_paths()
    if not all(path.exists() for path in paths):
        if getattr(config, "ALLOW_RANDOM_TM", False):
            return "random"
        raise FileNotFoundError(
            "実測TMが見つかりません: " + ", ".join(str(path) for path in paths)
            + "。PCごとに c-SPSA/data/TM/ へ配置してください"
        )
    digest = hashlib.sha256()
    block = 1 << 20
    for path in paths:
        size = path.stat().st_size
        digest.update(f"{path.name}:{size}".encode())
        with path.open("rb") as handle:
            digest.update(handle.read(block))
            handle.seek(max(size - block, 0))
            digest.update(handle.read(block))
    return digest.hexdigest()[:16]


def quantize_phase(w):
    r"""位相を :math:`[0, 2\pi)` に折り返し、SLM で表示可能な256階調に量子化する。

    実際の SLM は連続位相を表示できず 8bit（256階調）で量子化される。
    このハードウェア制約をシミュレーション側にも課すことで、
    ``sim`` と ``real`` の挙動を近づける。

    出力される離散値は :math:`\{0, \Delta, 2\Delta, \ldots, 255\Delta\}`、
    ここで :math:`\Delta = 2\pi/256 \approx 0.02454` rad。

    Args:
        w (torch.Tensor): 任意形状の実数テンソル。値域の制限はなく、
            負値や :math:`2\pi` 超も受け付ける。

    Returns:
        torch.Tensor: 同じ形状のテンソル。値域 :math:`[0, 2\pi)` の256離散値。

    Note:
        :meth:`Trainer._capture <modules_basic.trainer.Trainer>` において
        **SLM 位相 ``W`` にのみ** 適用される。MNIST 画像由来の位相は
        量子化しない（画像位相は入力光そのものを表す想定であり、
        SLM の階調制約とは別のため）。

        摂動 ``ck * delta`` は量子化の **前** に ``W`` へ加算されるので、
        摂動後の位相も256階調に丸められる（実機の挙動と一致）。

        最適化対象の ``W`` 自体はクリップも折り返しもされず実数値のまま
        蓄積される。折り返しは表示直前に行われるだけなので、
        保存された ``W_phase_final.pth`` は :math:`[0, 2\pi)` の外の値を含みうる。
    """
    two_pi = 2 * math.pi
    w_mod = torch.fmod(w, two_pi)
    w_mod = torch.where(w_mod < 0, w_mod + two_pi, w_mod)
    step = two_pi / 256
    return torch.floor(w_mod / step) * step


class OpticalSystem:
    """SLM → 散乱媒質 → カメラ の光学系。

    :meth:`capture` が唯一の測定入口で、モードによる差異は内部に隠蔽される。
    引数は取らず、設定はすべて :mod:`~modules_basic.config` から読む。

    Attributes:
        mode (str): ``"real"`` または ``"sim"``。
        call_count (int): 撮影（または TM 計算）した画像の **累計枚数**。
            実機での実験時間の指標であり、学習ループのプログレスバーに
            ``shots`` として表示される。

    Raises:
        ValueError: :data:`~modules_basic.config.MODE` が
            ``"real"`` / ``"sim"`` 以外のとき。
        FileNotFoundError: ``"real"`` モードで
            :data:`~modules_basic.config.MATLAB_DIR` が存在しないとき。

    Examples:
        >>> optical = OpticalSystem()
        >>> intensity = optical.capture(phi)   # phi: (B, H, W)
        >>> optical.close()                     # MATLAB Engine を終了

    Note:
        ``"real"`` モードで初期化が途中で失敗した場合、MATLAB プロセスを
        残さないよう :meth:`close` を呼んでから例外を送出する。
        プロセスが残るとカメラを掴んだままになり、次回以降の実行が
        「デバイスがインストールされていません」で失敗し続けるため。
    """

    def __init__(self):
        self.mode = config.MODE
        self.call_count = 0  # カメラ撮影（またはTM計算）した画像の累計枚数
        self._engine = None
        self._tm = None

        if self.mode == "real":
            # 初期化の途中で失敗してもMATLABプロセスを残さない。
            # 残るとカメラを掴んだままになり、次回以降の実行が
            # 「デバイスがインストールされていません」で失敗し続ける。
            try:
                self._start_matlab()
            except Exception:
                self.close()
                raise
        elif self.mode == "sim":
            self._load_or_create_tm()
        else:
            raise ValueError(f"config.MODE が不正です: {self.mode}（'real' か 'sim'）")

    # ---------------------------------------------------------
    # 公開API
    # ---------------------------------------------------------

    def capture(self, phi):
        """位相パターンを SLM に表示し、カメラ強度画像を取得する。

        Args:
            phi (torch.Tensor): 合成位相 ``(B, SLM_SIZE, SLM_SIZE)``。
                MNIST 画像位相と量子化済み SLM 位相の和。

        Returns:
            torch.Tensor: 強度画像 ``(B, CCD_SIZE, CCD_SIZE)``、
            dtype ``float32``、値域 ``[0, 10]``。

        Note:
            :attr:`call_count` が ``B`` だけ増える。
        """
        if self.mode == "real":
            intensity = self._capture_real(phi)
        else:
            intensity = self._capture_sim(phi)

        self.call_count += phi.shape[0]
        return self._normalize_each(intensity)

    def close(self):
        """MATLAB Engine を終了する。

        ``sim`` モードでは何もしない。学習中に例外が起きても MATLAB
        プロセスが残らないよう、呼び出し側の ``finally`` から必ず呼ぶこと。
        """
        if self._engine is not None:
            self._engine.quit()
            self._engine = None
            print("[OPTICS] MATLAB Engine を終了しました")

    # ---------------------------------------------------------
    # realモード
    # ---------------------------------------------------------

    def _start_matlab(self):
        """MATLAB Engine を起動し、検索パスを通して装置を初期化する。

        ``matlab.engine.start_matlab()`` で起動した MATLAB の検索パスには
        :data:`~modules_basic.config.MATLAB_DIR` が含まれていない。
        そのまま ``matlab_init`` を呼ぶと次のエラーになる。

        .. code-block:: text

            MatlabExecutionError: 関数または変数 'matlab_init' が認識されません。

        そのため起動直後に2つのディレクトリを ``addpath`` する。

        .. list-table::
           :header-rows: 1
           :widths: 40 60

           * - 追加するパス
             - そこにある関数
           * - ``MATLAB_DIR``
             - ``matlab_init``, ``slm_camera_sync_realimag_phase4``
           * - ``MATLAB_DIR/npy-matlab``
             - ``writeNPY``\\ （``.npy`` 書き出しに必要）

        Raises:
            FileNotFoundError: :data:`~modules_basic.config.MATLAB_DIR` が
                存在しないとき。MATLAB 起動前に検査して原因を明示する。

        Note:
            SLM のディスプレイ番号やカメラ設定は ``matlab_init.m`` 側が持つため、
            Python 側からディスプレイを開閉してはいけない
            （二重オープンや意図しないクローズで表示が壊れる）。

            ``matlab_init.m`` は初期化済みフラグ ``is_oe_dnn_initialized`` を
            持つため、2回目以降の呼び出しでは装置の再初期化がスキップされる。
        """
        import matlab.engine  # MATLABがインストールされた環境でのみimport可能

        if not config.MATLAB_DIR.exists():
            raise FileNotFoundError(
                f"config.MATLAB_DIR が存在しません: {config.MATLAB_DIR}\n"
                f"matlab_init.m のあるフォルダを指定してください。")

        print("[OPTICS] MATLAB Engine を起動しています...")
        self._engine = matlab.engine.start_matlab()

        # .mファイルの場所を検索パスに追加する。
        # これを行わないと matlab_init が「認識されません」というエラーになる。
        # npy-matlab/ には intensity.npy の書き出しに使う writeNPY.m がある。
        self._engine.addpath(str(config.MATLAB_DIR), nargout=0)
        npy_matlab_dir = config.MATLAB_DIR / "npy-matlab"
        if npy_matlab_dir.exists():
            self._engine.addpath(str(npy_matlab_dir), nargout=0)
        print(f"[OPTICS] MATLAB検索パスに追加: {config.MATLAB_DIR}")

        # SLMのディスプレイ番号・カメラの設定はすべて matlab_init.m 側が持つ。
        # Python側からディスプレイを開閉してはいけない
        # （二重オープンや意図しないクローズで表示が壊れる）。
        self._engine.matlab_init(nargout=0)

        # matlab_init の既定状態は、参照光の較正向けに
        # 「物体光路=閉、参照光路=開」になっている。通常のc-SPSA学習では
        # SLMで変調した物体光だけを撮影するため、撮影開始前に反転する。
        self._engine.ref_shutter(0, nargout=0)
        self._engine.evalin(
            "base",
            'writeline(shutter_global, "OPEN:1"); pause(0.5);',
            nargout=0,
        )
        print("[OPTICS] 学習用シャッター設定完了（物体光路=開, 参照光路=閉）")

        print("[OPTICS] MATLAB Engine 起動完了")

    def _capture_real(self, phi):
        """MATLAB 経由で実機の SLM 表示とカメラ撮影を行う。

        手順:

        1. 複素振幅 :math:`e^{i\\phi}` を計算し CPU 上の numpy 配列にする
        2. 軸を ``(B,H,W) → (H,W,B)`` に入れ替える（MATLAB の列優先に合わせる）
        3. 実部・虚部を ``matlab.double`` でラップして
           ``slm_camera_sync_realimag_phase4`` を呼ぶ
        4. MATLAB が ``intensity.npy`` を書き出すのをポーリングで待つ
        5. 読み込んで軸を ``(H,W,B) → (B,H,W)`` に戻す

        Args:
            phi (torch.Tensor): 合成位相 ``(B, SLM_SIZE, SLM_SIZE)``。

        Returns:
            torch.Tensor: 正規化前の強度 ``(B, CCD_SIZE, CCD_SIZE)``。

        Raises:
            TimeoutError: ``max(60, B * 0.5)`` 秒待っても
                ``intensity.npy`` が現れないとき。

        Note:
            撮影を依頼する **前** に既存の ``intensity.npy`` を必ず削除する。
            待機条件がファイルの「存在」であるため、前回の撮影結果が残っていると
            それを今回の結果と誤認してしまい、実験が無言で誤ったデータのまま
            進行する。削除しておけば、撮影に失敗した場合は古いデータを読むのではなく
            タイムアウトで明示的に落ちる。

            バッチ1枚のとき MATLAB は ``(H, W)`` の2次元配列を返すため、
            ``ndim == 2`` の場合は末尾に軸を追加している。
        """
        import matlab

        batch_size = phi.shape[0]
        intensity_path = config.MATLAB_DIR / "intensity.npy"

        # 前回の撮影結果が残っていると、それを今回の結果と誤認してしまう。
        # 撮影を依頼する前に必ず削除しておく。
        intensity_path.unlink(missing_ok=True)

        # SLMに表示する複素振幅 exp(i*phi) を実部・虚部に分けてMATLABへ渡す。
        # MATLAB側の期待する形状は (H, W, B)。
        field = torch.exp(1j * phi).detach().cpu().numpy()
        field = np.transpose(field, (1, 2, 0))
        self._engine.slm_camera_sync_realimag_phase4(
            matlab.double(np.real(field).astype(np.float64).tolist()),
            matlab.double(np.imag(field).astype(np.float64).tolist()),
            intensity_path.name,
            nargout=0,
        )

        # MATLABが撮影結果を intensity.npy に書き出すのを待つ
        timeout = max(60, batch_size * 0.5)
        start = time.time()
        time.sleep(0.05)
        while not intensity_path.exists():
            time.sleep(0.01)
            if time.time() - start > timeout:
                raise TimeoutError(
                    f"MATLABが {intensity_path} を書き出しませんでした"
                    f"（{timeout:.0f}秒待機）")

        intensity = np.load(intensity_path).astype(np.float32)
        if intensity.ndim == 2:  # バッチ1枚のときは (H, W) で返ってくる
            intensity = intensity[:, :, np.newaxis]
        intensity = np.transpose(intensity, (2, 0, 1))  # (H, W, B) → (B, H, W)
        return torch.from_numpy(intensity).to(config.DEVICE)

    # ---------------------------------------------------------
    # simモード
    # ---------------------------------------------------------

    def _load_or_create_tm(self):
        r"""透過行列を読み込む。無ければランダム TM を生成する。

        実測 TM は実部・虚部が別ファイルに分かれている（測定装置の出力形式に
        合わせたもの）。期待される形状は ``(CCD_SIZE², SLM_SIZE²)``。

        ファイルが無い場合はランダムな複素ガウス行列を生成する。
        :math:`1/\sqrt{N}` でスケールするのは出力強度の期待値を入力と
        同程度に保つためで、強い散乱媒質のモデルとして標準的。

        Warning:
            ランダム TM は ``(SLM_SIZE², SLM_SIZE²)`` の **正方行列** として
            作られる。:meth:`_capture_sim` の最後で
            ``(B, CCD_SIZE, CCD_SIZE)`` に reshape するため、
            ``SLM_SIZE != CCD_SIZE`` の場合は要素数が合わず
            :exc:`RuntimeError` になる。

        Note:
            ``SLM_SIZE=128`` のとき TM は ``16384 × 16384`` の complex64
            = 約 **2.1 GB** となり、メモリを大量に消費する。
        """
        n = config.SLM_SIZE
        real_path, imag_path = tm_paths()

        if real_path.exists() and imag_path.exists():
            # complex64 の配列へ実部・虚部を直接書き込む。`real + 1j * imag` は
            # complex128 の一時配列を2つ作り、128px では約10GBを一時的に使うため、
            # 1台のPCで複数の探索を同時に動かすとメモリが足りなくなる。
            # 保存ファイルの並び（列優先など）に合わせて確保すると、コピーが連続読みになり
            # 速い。従来の読み込み方で作られる行列とも同じ並びになる。
            real = np.load(real_path, mmap_mode="r")
            order = "F" if real.flags.f_contiguous and not real.flags.c_contiguous else "C"
            tm = np.empty(real.shape, dtype=np.complex64, order=order)
            tm.real = real
            tm.imag = np.load(imag_path, mmap_mode="r")
            del real
            self._tm = torch.from_numpy(tm).to(config.DEVICE)
            print(f"[OPTICS] 実測TMを読み込みました: {self._tm.shape}")
        else:
            n_pixels = n ** 2
            self._tm = (
                torch.randn(n_pixels, n_pixels, device=config.DEVICE)
                + 1j * torch.randn(n_pixels, n_pixels, device=config.DEVICE)
            ) / n_pixels ** 0.5
            print("[OPTICS] 実測TMが見つからないため、ランダムTMを生成しました")

    def _capture_sim(self, phi):
        r"""透過行列との行列積で散乱媒質の伝搬を模擬する。

        SLM 画素 :math:`j` の複素振幅を :math:`E_j = e^{i\phi_j}`、
        透過行列を :math:`T` とすると、CCD 画素 :math:`m` の強度は

        .. math::

            I_m = \left| \sum_j T_{mj} E_j \right|^2

        これはコヒーレント光が線形な散乱媒質を透過する現象のモデルである。

        Args:
            phi (torch.Tensor): 合成位相 ``(B, SLM_SIZE, SLM_SIZE)``。

        Returns:
            torch.Tensor: 正規化前の強度 ``(B, CCD_SIZE, CCD_SIZE)``。
        """
        batch_size = phi.shape[0]
        field = torch.exp(1j * phi).reshape(batch_size, -1)
        output = field @ self._tm.T
        intensity = output.abs() ** 2
        return intensity.reshape(batch_size, config.CCD_SIZE, config.CCD_SIZE)

    # ---------------------------------------------------------
    # 共通処理
    # ---------------------------------------------------------

    @staticmethod
    def _normalize_each(intensity):
        """画像ごとに ``[0, 10]`` へ正規化する。

        バッチ内の各サンプルで独立に min/max を取る。実機カメラの露光時間・
        ゲイン・光源強度のばらつきを吸収し、絶対的な明るさではなく
        **空間的な強度分布** だけが分類に使われるようにするのが目的。

        Args:
            intensity (torch.Tensor): 強度 ``(B, H, W)``。

        Returns:
            torch.Tensor: 同じ形状。各画像の最大値は必ず 10、最小値は必ず 0。

        Note:
            この正規化により「どのクラスが明るいか」という絶対情報は失われる。
            ゼロ除算対策として分母に ``1e-8`` を加算している。
        """
        flat = intensity.reshape(intensity.shape[0], -1)
        lo = flat.min(dim=1, keepdim=True).values
        hi = flat.max(dim=1, keepdim=True).values
        flat = 10.0 * (flat - lo) / (hi - lo + 1e-8)
        return flat.reshape(intensity.shape)
