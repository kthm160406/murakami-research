"""MATLAB・SLM・カメラを使わないrealモード内部スモークテスト。"""
from __future__ import annotations

import sys
import types
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import torch
from torch.utils.data import TensorDataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from modules_basic import config  # noqa: E402
from modules_basic.optics import OpticalSystem  # noqa: E402
from modules_basic.trainer import Trainer  # noqa: E402


class FakeMatlabEngine:
    """MATLAB呼出しを記録し、模擬カメラ強度をNPYで返す。"""

    def __init__(self, output_dir: Path, ccd_size: int):
        self.output_dir = output_dir
        self.ccd_size = ccd_size
        self.added_paths: list[str] = []
        self.initialized = False
        self.object_path_open = False
        self.reference_path_open = True
        self.capture_calls = 0
        self.quit_called = False

    def addpath(self, path, nargout=0):
        self.added_paths.append(path)

    def matlab_init(self, nargout=0):
        self.initialized = True

    def ref_shutter(self, on, nargout=0):
        self.reference_path_open = bool(on)

    def evalin(self, workspace, command, nargout=0):
        if workspace != "base" or "OPEN:1" not in command:
            raise AssertionError("物体光路を開くMATLABコマンドを期待しています")
        self.object_path_open = True

    def slm_camera_sync_realimag_phase4(
        self, real, imag, out_filename, nargout=0
    ):
        real_array = np.asarray(real, dtype=np.float64)
        imag_array = np.asarray(imag, dtype=np.float64)
        if real_array.shape != imag_array.shape or real_array.ndim != 3:
            raise AssertionError("MATLAB入力は同形状の(H, W, B)である必要があります")

        batch_size = real_array.shape[2]
        row = np.arange(self.ccd_size, dtype=np.float32)[:, None, None]
        col = np.arange(self.ccd_size, dtype=np.float32)[None, :, None]
        batch = np.arange(batch_size, dtype=np.float32)[None, None, :]
        field_signal = (
            np.abs(real_array[: self.ccd_size, : self.ccd_size])
            + np.abs(imag_array[: self.ccd_size, : self.ccd_size])
        ).astype(np.float32)
        intensity = field_signal + row + 0.5 * col + 0.25 * batch + 1.0
        if batch_size == 1:
            intensity = intensity[:, :, 0]
        np.save(self.output_dir / out_filename, intensity)
        self.capture_calls += 1

    def quit(self):
        self.quit_called = True


def fake_matlab_modules(engine: FakeMatlabEngine):
    """``import matlab``と``import matlab.engine``用のモックを返す。"""
    matlab_module = types.ModuleType("matlab")
    matlab_module.__path__ = []
    matlab_module.double = lambda value: value
    engine_module = types.ModuleType("matlab.engine")
    engine_module.start_matlab = lambda: engine
    matlab_module.engine = engine_module
    return {"matlab": matlab_module, "matlab.engine": engine_module}


@contextmanager
def patched_real_config(matlab_dir: Path):
    """小さいCPU設定へ一時変更し、終了後に元へ戻す。"""
    values = {
        "MODE": "real",
        "DEVICE": torch.device("cpu"),
        "MATLAB_DIR": matlab_dir,
        "SLM_SIZE": 4,
        "CCD_SIZE": 4,
        "NUM_CLASSES": 2,
        "NUM_CLUSTERS": 2,
        "TRAIN_SIZE_PER_CLASS": 2,
        "BATCH_SIZE": 2,
        "EPOCHS": 1,
        "INITIAL_PHASE_SEED": 123,
        "CLUSTER_KMEANS_SEED": 456,
        "MLP_INPUT_PIXELS": 4,
        "MLP_PIXEL_INDICES": (0, 1, 2, 3),
        "PIXEL_SELECTION_SEED": None,
        "CLASSIFIER_HIDDEN_DIMS": (4,),
        "CLASSIFIER_DROPOUT": 0.0,
    }
    with ExitStack() as stack:
        for name, value in values.items():
            stack.enter_context(mock.patch.object(config, name, value))
        yield


class RealModeInternalTest(unittest.TestCase):
    def test_matlab_initialization_capture_and_close(self):
        """MATLAB初期化からNPY読取、正規化、終了までを通す。"""
        with TemporaryDirectory() as temporary_dir:
            matlab_dir = Path(temporary_dir)
            (matlab_dir / "npy-matlab").mkdir()
            engine = FakeMatlabEngine(matlab_dir, ccd_size=4)
            modules = fake_matlab_modules(engine)

            with patched_real_config(matlab_dir), mock.patch.dict(sys.modules, modules):
                optical = OpticalSystem()
                self.assertTrue(engine.initialized)
                self.assertTrue(engine.object_path_open)
                self.assertFalse(engine.reference_path_open)
                self.assertEqual(
                    engine.added_paths,
                    [str(matlab_dir), str(matlab_dir / "npy-matlab")],
                )

                # 古い結果が残っていても、capture前に削除されて新しい結果へ置換される。
                np.save(matlab_dir / "intensity.npy", np.zeros((1, 1), np.float32))
                intensity = optical.capture(torch.zeros((2, 4, 4)))
                self.assertEqual(tuple(intensity.shape), (2, 4, 4))
                self.assertEqual(intensity.dtype, torch.float32)
                self.assertTrue(torch.isfinite(intensity).all())
                self.assertTrue(torch.all(intensity >= 0))
                self.assertTrue(torch.all(intensity <= 10))
                self.assertEqual(optical.call_count, 2)

                # MATLABが2次元で返すバッチ1枚の場合も(B,H,W)へ復元される。
                single = optical.capture(torch.zeros((1, 4, 4)))
                self.assertEqual(tuple(single.shape), (1, 4, 4))
                self.assertEqual(optical.call_count, 3)

                optical.close()
                self.assertTrue(engine.quit_called)
                self.assertIsNone(optical._engine)

    def test_missing_matlab_directory_fails_before_start(self):
        """MATLAB_DIR不正時はEngineを起動する前に明示的に停止する。"""
        with TemporaryDirectory() as temporary_dir:
            missing_dir = Path(temporary_dir) / "missing"
            engine = FakeMatlabEngine(missing_dir, ccd_size=4)
            modules = fake_matlab_modules(engine)
            with patched_real_config(missing_dir), mock.patch.dict(sys.modules, modules):
                with self.assertRaises(FileNotFoundError):
                    OpticalSystem()
            self.assertFalse(engine.initialized)
            self.assertFalse(engine.quit_called)

    def test_one_epoch_training_through_real_capture_path(self):
        """real撮影経路を使ってc-SPSAとMLPの1エポックを完走する。"""
        with TemporaryDirectory() as temporary_dir:
            matlab_dir = Path(temporary_dir)
            (matlab_dir / "npy-matlab").mkdir()
            engine = FakeMatlabEngine(matlab_dir, ccd_size=4)
            modules = fake_matlab_modules(engine)
            images = torch.linspace(0, 2 * np.pi, 8 * 4 * 4).reshape(8, 1, 4, 4)
            labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
            dataset = TensorDataset(images, labels)
            index_map = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}

            with (
                patched_real_config(matlab_dir),
                mock.patch.dict(sys.modules, modules),
                mock.patch("modules_basic.trainer.visualize.save_pixel_selection"),
            ):
                optical = OpticalSystem()
                try:
                    trainer = Trainer(optical, dataset, index_map)
                    trainer.run(1)
                    predictions = trainer.predict(images[:2])
                    self.assertEqual(tuple(predictions.shape), (2,))
                    self.assertEqual(len(trainer.loss_log), 2)
                    self.assertGreater(optical.call_count, 0)
                    self.assertGreater(engine.capture_calls, 0)
                finally:
                    optical.close()
                self.assertTrue(engine.quit_called)


if __name__ == "__main__":
    unittest.main()
