"""結果の可視化。

Plotly で描画し、図はすべて :data:`~modules_basic.config.RESULTS_DIR` に
保存する。PNG は kaleido 経由で書き出し、同時に対話操作できる HTML も出力する
（HTML はブラウザで拡大・ホバー値表示ができるため、128×128 の細かいパターンの
確認に便利）。

描画方針
--------
================== ==============================================
対象               カラーマップ
================== ==============================================
SLM位相パターン    虹色（Jet）／白黒（Greys）の2種類を出力
選択CCDピクセル    白地に青（選択位置）
クラス別CCD強度    Inferno（暗→明）＋選択ピクセル位置
混同行列           Blues（単色の量的表現）
学習曲線           系列色の実線＋薄い背景（損失=青、精度=緑）
================== ==============================================

選択ピクセルはCCD全体の共通マスクとして1枚にまとめる。学習曲線は
per-batch の生データを太線で描く（移動平均は重ねない）。

生成されるファイル
------------------
.. list-table::
   :header-rows: 1

   * - ファイル
     - 生成タイミング
   * - ``selected_pixels.png`` / ``.html``
     - 学習開始前
   * - ``execution_log.txt``
     - 実行開始から終了まで
   * - ``class_intensity_distributions.png`` / ``.html``
     - 学習・評価完了後
   * - ``training_curves.png`` / ``.html``
     - 学習・評価完了後
   * - ``confusion_matrix.png`` / ``.html``
     - 学習・評価完了後
   * - ``W_phase_final.pth``
     - 学習・評価完了後
   * - ``W_phase_final.png`` / ``.html``
     - 学習・評価完了後（虹色）
   * - ``W_phase_final_gray.png`` / ``.html``
     - 学習・評価完了後（白黒）

Note:
    ``kaleido`` は内部でヘッドレス Chromium を使用する。未導入の場合
    ``fig.write_image`` が失敗するが、HTML 出力は影響を受けない。
"""
import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from . import config

# ============================================================
# 共通デザイン
# ============================================================
FONT_FAMILY = "system-ui, 'Segoe UI', sans-serif"
INK         = "#1a1a1a"
INK_MUTED   = "#6b7280"
SURFACE     = "#ffffff"
GRID        = "#a7a7a7"

# 学習曲線の系列色
LOSS_COLOR = "#2563eb"  # 青
ACC_COLOR  = "#059669"  # 緑

SELECTED_PIXEL_COLOR = "#2563eb"
UNSELECTED_PIXEL_COLOR = "#f8fafc"


def _rgba(hex_color, alpha):
    """'#rrggbb' を rgba(...) 文字列に変換する（背景の薄い塗りに使う）。"""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _colorbar(text, thickness=14):
    """カラーバーの設定。タイトルはバーの右横に90度回転して置く。"""
    return dict(
        title=dict(text=text, side="right", font=dict(size=13, color=INK)),
        thickness=thickness, len=0.9, outlinewidth=0,
    )


def _apply_layout(fig, title, height, width):
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=INK, family=FONT_FAMILY), x=0.5,
                   xanchor="center"),
        font=dict(family=FONT_FAMILY, color=INK, size=13),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        height=height,
        width=width,
        margin=dict(l=60, r=40, t=70, b=55),
    )


def _save(fig, name):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = config.RESULTS_DIR / f"{name}.png"
    html_path = config.RESULTS_DIR / f"{name}.html"
    fig.write_image(png_path, scale=2)
    fig.write_html(html_path, include_plotlyjs="cdn")
    print(f"[SAVE] {png_path}")
    print(f"[SAVE] {html_path}")


def _to_numpy(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


# ============================================================
# 学習曲線
# ============================================================

def save_training_curves(loss_log, accuracy_log):
    """バッチごとの損失と精度の推移を保存する。

    2段のサブプロット（上: 損失、下: 精度）に、それぞれ1本の太線を描く。
    横軸 ``Step`` は実行開始からの累積バッチ数で、エポック境界は図示されない。

    Args:
        loss_log (list[float]): バッチごとの損失
            (:attr:`Trainer.loss_log <modules_basic.trainer.Trainer>`)。
        accuracy_log (list[float]): バッチ時点での累積訓練精度 [%]。

    Note:
        ``training_curves.png`` / ``.html`` を生成する（900 × 640 px）。
        凡例は表示しない（サブプロットのタイトルで識別できるため）。
    """
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                        subplot_titles=("Training loss", "Training accuracy"))

    _add_curve(fig, loss_log, LOSS_COLOR, row=1)
    _add_curve(fig, accuracy_log, ACC_COLOR, row=2)

    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy (%)", row=2, col=1)
    # 横軸の目盛りとラベルは両方のサブプロットに表示する
    fig.update_xaxes(title_text="Step", row=1, col=1)
    fig.update_xaxes(title_text="Step", row=2, col=1)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False,
                    linecolor=GRID, tickcolor=INK_MUTED, showticklabels=True)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False,
                    linecolor=GRID, tickcolor=INK_MUTED)

    _apply_layout(fig, "c-SPSA training progress", height=640, width=900)
    fig.update_layout(showlegend=False)
    for annotation in fig.layout.annotations:  # サブプロットのタイトルを整える
        annotation.font.update(size=15, color=INK)
    _save(fig, "training_curves")


def _add_curve(fig, values, color, row):
    """per-batch の推移を太線で描き、系列色の薄い背景を敷く。"""
    values = np.asarray(values, dtype=float)
    steps = np.arange(len(values))

    # そのサブプロットの描画領域に、系列色の薄い背景を敷く
    fig.add_shape(type="rect", xref="x domain", yref="y domain",
                 x0=0, y0=0, x1=1, y1=1, fillcolor=_rgba(color, 0.06),
                 line_width=0, layer="below", row=row, col=1)

    fig.add_trace(
        go.Scatter(x=steps, y=values, mode="lines",
                   line=dict(color=color, width=2.5),
                   hovertemplate="step %{x}<br>%{y:.3f}<extra></extra>"),
        row=row, col=1,
    )


# ============================================================
# ピクセル選択結果
# ============================================================

def save_pixel_selection(class_pixels):
    """MLPへ入力する全選択ピクセルを1枚のCCDマスクとして表示する。

    内部では選択インデックスをクラス別リストとして保持しているが、MLPは
    それらを連結して全て使用する。この図も実際の入力と同じくリストの和集合を
    1枚の ``CCD_SIZE × CCD_SIZE`` グリッドに表示する。

    Args:
        class_pixels (list[torch.Tensor]): 内部でクラス別に保持されている
            選択画素インデックス。全要素を連結して表示する。

    Note:
        ``selected_pixels.png`` / ``.html`` を生成する（760 × 760 px）。
        HTMLでは各セルにホバーすると行、列、flatten後のインデックス、
        選択状態を確認できる。
    """
    n = config.CCD_SIZE
    selected = np.unique(np.concatenate([
        _to_numpy(pixels).astype(np.int64, copy=False)
        for pixels in class_pixels
    ]))
    if selected.size == 0:
        raise ValueError("選択ピクセルがありません")
    if selected.min() < 0 or selected.max() >= n * n:
        raise ValueError(f"選択ピクセルは0～{n * n - 1}の範囲にしてください")

    mask = np.zeros((n, n), dtype=np.uint8)
    mask.flat[selected] = 1
    flat_indices = np.arange(n * n).reshape(n, n)

    fig = go.Figure(go.Heatmap(
        z=mask,
        customdata=flat_indices,
        zmin=0,
        zmax=1,
        colorscale=[
            [0.0, UNSELECTED_PIXEL_COLOR],
            [0.499, UNSELECTED_PIXEL_COLOR],
            [0.5, SELECTED_PIXEL_COLOR],
            [1.0, SELECTED_PIXEL_COLOR],
        ],
        showscale=False,
        xgap=0.5,
        ygap=0.5,
        hovertemplate=(
            "row %{y}<br>col %{x}<br>index %{customdata}"
            "<br>selected %{z}<extra></extra>"
        ),
    ))

    # 画像の慣習に合わせて行0を上に置き、CCD全体を正方形で表示する。
    tick_values = list(range(0, n, 16))
    fig.update_xaxes(title_text="CCD column", range=[-0.5, n - 0.5],
                     tickmode="array", tickvals=tick_values,
                     showgrid=False, zeroline=False)
    fig.update_yaxes(title_text="CCD row", range=[n - 0.5, -0.5],
                     tickmode="array", tickvals=tick_values,
                     scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False)

    total_pixels = n * n
    title = f"Selected CCD pixels — {selected.size:,} / {total_pixels:,}"
    _apply_layout(fig, title, height=760, width=760)
    fig.update_layout(showlegend=False)
    _save(fig, "selected_pixels")


# ============================================================
# クラス別の最終CCD強度分布
# ============================================================

def save_class_intensity_distributions(intensity, labels, class_pixels=None):
    """学習済み位相によるCCD強度をクラス別に平均して保存する。

    テスト推論で実際に分類器へ渡した正規化後強度を使用する。全クラスで
    ``0～10`` の共通カラースケールを使うため、空間分布を同じ基準で比較できる。
    ``class_pixels`` が指定された場合は、MLP入力位置を水色の円で重ねる。

    Args:
        intensity (torch.Tensor): テスト画像ごとのCCD強度
            ``(N, CCD_SIZE, CCD_SIZE)``。値域は ``[0, 10]``。
        labels (torch.Tensor): 正解クラス ``(N,)``。
        class_pixels (list[torch.Tensor], optional): MLP入力として選択された
            CCD画素。内部のクラス別区分は使わず、全画素を同じ印で表示する。

    Note:
        ``class_intensity_distributions.png`` / ``.html`` を生成する。
        表示するのは個々の画像ではなく、各クラスのテスト画像に対する平均強度。
    """
    values = _to_numpy(intensity)
    targets = _to_numpy(labels).astype(np.int64, copy=False)
    expected_shape = (config.CCD_SIZE, config.CCD_SIZE)
    if values.ndim != 3 or tuple(values.shape[1:]) != expected_shape:
        raise ValueError(
            f"CCD強度は(N, {config.CCD_SIZE}, {config.CCD_SIZE})にしてください: "
            f"{values.shape}"
        )
    if targets.ndim != 1 or len(targets) != len(values):
        raise ValueError("CCD強度とラベルのサンプル数が一致しません")

    n_classes = config.NUM_CLASSES
    class_maps = []
    class_counts = []
    for class_id in range(n_classes):
        class_values = values[targets == class_id]
        if len(class_values) == 0:
            raise ValueError(f"クラス{class_id}のテスト画像がありません")
        class_maps.append(class_values.mean(axis=0))
        class_counts.append(len(class_values))

    n_cols = int(np.ceil(np.sqrt(n_classes)))
    n_rows = int(np.ceil(n_classes / n_cols))
    titles = [
        f"Class {class_id} mean (n={class_counts[class_id]})"
        for class_id in range(n_classes)
    ]
    titles.extend([""] * (n_rows * n_cols - n_classes))
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )

    if class_pixels is not None:
        selected = np.unique(np.concatenate([
            _to_numpy(pixels).astype(np.int64, copy=False)
            for pixels in class_pixels
        ]))
        selected_x = selected % config.CCD_SIZE
        selected_y = selected // config.CCD_SIZE
    else:
        selected_x = selected_y = np.array([], dtype=np.int64)

    for class_id, class_map in enumerate(class_maps):
        row = class_id // n_cols + 1
        col = class_id % n_cols + 1
        fig.add_trace(
            go.Heatmap(
                z=class_map,
                coloraxis="coloraxis",
                hovertemplate=(
                    f"class {class_id}<br>CCD row %{{y:.0f}}<br>CCD column %{{x:.0f}}"
                    "<br>normalized mean intensity %{z:.6f}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )
        if selected_x.size:
            fig.add_trace(
                go.Scatter(
                    x=selected_x,
                    y=selected_y,
                    mode="markers",
                    name="MLP input pixels",
                    legendgroup="selected_pixels",
                    showlegend=class_id == 0,
                    marker=dict(
                        symbol="circle-open",
                        size=6,
                        color="#22d3ee",
                        line=dict(color="#22d3ee", width=1.5),
                    ),
                    customdata=class_map[selected_y, selected_x],
                    hovertemplate=(
                        f"class {class_id} — MLP input pixel"
                        "<br>CCD row %{y:.0f}<br>CCD column %{x:.0f}"
                        "<br>normalized mean intensity %{customdata:.6f}"
                        "<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )

        axis_number = class_id + 1
        x_axis = "x" if axis_number == 1 else f"x{axis_number}"
        fig.update_xaxes(
            title_text="CCD column",
            range=[-0.5, config.CCD_SIZE - 0.5],
            showgrid=False,
            zeroline=False,
            row=row,
            col=col,
        )
        fig.update_yaxes(
            title_text="CCD row",
            range=[config.CCD_SIZE - 0.5, -0.5],
            scaleanchor=x_axis,
            scaleratio=1,
            showgrid=False,
            zeroline=False,
            row=row,
            col=col,
        )

    fig.update_layout(
        coloraxis=dict(
            colorscale="Inferno",
            cmin=0,
            cmax=10,
            colorbar=_colorbar("normalized intensity", thickness=16),
        ),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.08),
    )
    _apply_layout(
        fig,
        "Class-wise mean CCD intensity — MNIST phase + learned TP",
        height=390 * n_rows,
        width=420 * n_cols + 80,
    )
    _save(fig, "class_intensity_distributions")


# ============================================================
# 混同行列（テスト結果）
# ============================================================

def save_confusion_matrix(matrix, class_names=None):
    """混同行列を、各セルに枚数を書き込んだ表として保存する。

    行 = 実際のクラス、列 = 予測クラス、セルの値 = 枚数。
    対角成分が正解数、非対角が誤分類の内訳を表す。

    Args:
        matrix (numpy.ndarray): ``(NUM_CLASSES, NUM_CLASSES)`` の整数配列。
        class_names (list[str], optional): 各クラスの表示名。
            省略時は ``0, 1, ...`` の連番。

    Note:
        ``confusion_matrix.png`` / ``.html`` を生成する（520 × 480 px）。

        セル値が最大値の半分を超える（＝色が濃い）場合は白文字にして
        可読性を保つ。
    """
    matrix = np.asarray(matrix)
    n = matrix.shape[0]
    if class_names is None:
        class_names = [str(c) for c in range(n)]

    fig = go.Figure(go.Heatmap(
        z=matrix, x=class_names, y=class_names, colorscale="Blues", zmin=0,
        colorbar=_colorbar("count"),
        hovertemplate="true %{y}<br>predicted %{x}<br>%{z} images<extra></extra>",
    ))

    # 各セルに枚数を数字で書き込む（色が濃いセルは白文字にして読めるようにする）
    threshold = matrix.max() / 2 if matrix.max() > 0 else 0
    for i in range(n):
        for j in range(n):
            fig.add_annotation(
                x=class_names[j], y=class_names[i], text=str(int(matrix[i, j])),
                showarrow=False,
                font=dict(size=15, color="white" if matrix[i, j] > threshold else INK),
            )

    fig.update_xaxes(title_text="Predicted class", showgrid=False, zeroline=False)
    fig.update_yaxes(title_text="True class", autorange="reversed",
                    showgrid=False, zeroline=False)

    _apply_layout(fig, "Confusion matrix (test)", height=480, width=520)
    _save(fig, "confusion_matrix")


# ============================================================
# 学習済みSLM位相パターン
# ============================================================

def save_phase_pattern(phase, filename="phase_pattern", style="rainbow"):
    """SLM位相パターンをヒートマップとして保存する。

    Args:
        phase (torch.Tensor or numpy.ndarray): 位相パターン
            ``(SLM_SIZE, SLM_SIZE)``。
        filename (str): 保存名のステム（**拡張子なし**）。
            ``<filename>.png`` と ``<filename>.html`` が生成される。
        style (str): ``"rainbow"``（虹色 Jet、既定）または
            ``"grayscale"``（白黒、大きい位相ほど白）。
            それ以外の値は ``"rainbow"`` として扱われる。

    Note:
        620 × 560 px で生成する。

    Warning:
        ``W`` は学習中に折り返しもクリップもされないため、保存された位相は
        :math:`[0, 2\\pi)` の外の値を含みうる（実際の実行例では
        ``-3.979 〜 10.736 rad``）。カラーバーはこの生の値域をそのまま表示する。
        **SLM に実際に表示されるのは**
        :func:`~modules_basic.optics.quantize_phase` 適用後の
        :math:`[0, 2\\pi)` の値であり、この図の値そのものではない。
    """
    values = _to_numpy(phase)

    if style == "grayscale":
        colorscale, reversescale = "Greys", True
        title = "Learned SLM phase pattern (grayscale)"
    else:
        colorscale, reversescale = "Jet", False
        title = "Learned SLM phase pattern"

    fig = go.Figure(go.Heatmap(
        z=values, colorscale=colorscale, reversescale=reversescale,
        colorbar=_colorbar("phase [rad]", thickness=16),
        hovertemplate="row %{y}<br>col %{x}<br>phase %{z:.2f} rad<extra></extra>",
    ))

    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1,
                    showgrid=False, showticklabels=False, zeroline=False)
    fig.update_xaxes(showgrid=False, showticklabels=False, zeroline=False)

    _apply_layout(fig, title, height=560, width=620)
    _save(fig, filename)
