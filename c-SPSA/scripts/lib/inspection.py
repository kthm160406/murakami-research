"""学習済み位相パターン (``.pth``) の要約表示と可視化。

``.pth`` は PyTorch のテンソルを pickle 形式で保存したバイナリファイルで、
任意のテンソルを汎用的にプレビューできる標準的な VS Code 拡張機能はない。
そのため中身をテキストで要約し、ヒートマップ画像として出力する。

学習スクリプト (``scripts/src/basic_cspsa.py``) からも単体スクリプト
(``scripts/src/inspect_phase.py``) からも呼び出せるよう、位相テンソルの統計表示と
図の保存をこのモジュールにまとめている。

Note:
    VS Code で ``.pth`` をプレビューする拡張機能
    (``percy.vscode-pydata-viewer``) を使う場合、torch が入った
    インタプリタを指定する必要がある。プロジェクトの ``.vscode/settings.json``
    で ``vscode-pydata-viewer.pythonPath`` を ``.venv`` に向けてある。
"""
import torch

from . import visualize


def load_phase(path):
    """``.pth`` ファイルから位相テンソルを読み込む。

    Args:
        path (str or pathlib.Path): 読み込む ``.pth`` のパス。

    Returns:
        torch.Tensor: 位相パターン ``(SLM_SIZE, SLM_SIZE)``。

    Note:
        ``map_location="cpu"`` により GPU 保存されたテンソルも CPU で読める。
        ``weights_only=True`` で pickle の任意コード実行を防ぐ。
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def describe_phase(phase, source=None):
    """位相テンソルの統計をコンソールに表示する。

    Args:
        phase (torch.Tensor): 位相パターン。
        source (str or pathlib.Path, optional): 読み込み元のパス。
            指定するとファイル名の行も出力する。

    Examples:
        出力形式:

        .. code-block:: text

            [INFO] ファイル      : C:\\...\\W_phase_final.pth
            [INFO] 中身の型      : Tensor
            [INFO] 形状          : (128, 128)  (SLMの縦×横ピクセル数)
            [INFO] dtype         : torch.float32
            [INFO] 値の範囲      : -3.979 〜 10.736 [rad]
            [INFO] 平均 ± 標準偏差: 3.137 ± 2.053 [rad]
    """
    if source is not None:
        print(f"[INFO] ファイル      : {source}")
    print(f"[INFO] 中身の型      : {type(phase).__name__}")
    print(f"[INFO] 形状          : {tuple(phase.shape)}  (SLMの縦×横ピクセル数)")
    print(f"[INFO] dtype         : {phase.dtype}")
    print(f"[INFO] 値の範囲      : {phase.min().item():.3f} 〜 {phase.max().item():.3f} [rad]")
    print(f"[INFO] 平均 ± 標準偏差: {phase.mean().item():.3f} ± {phase.std().item():.3f} [rad]")


def report_phase(phase, name="W_phase", source=None):
    """位相テンソルの統計を表示し、虹色版と白黒版の図を保存する。

    Args:
        phase (torch.Tensor): 位相パターン ``(SLM_SIZE, SLM_SIZE)``。
        name (str): 保存名のステム（拡張子なし）。
        source (str or pathlib.Path, optional): 読み込み元のパス。

    Note:
        生成されるファイル:

        ========== ==================================
        種類       ファイル名
        ========== ==================================
        虹色       ``<name>.png`` / ``<name>.html``
        白黒       ``<name>_gray.png`` / ``.html``
        ========== ==================================
    """
    describe_phase(phase, source)
    visualize.save_phase_pattern(phase, filename=name, style="rainbow")
    visualize.save_phase_pattern(phase, filename=f"{name}_gray", style="grayscale")
