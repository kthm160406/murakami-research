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
カメラ強度マップ   白黒（グレースケール、明るいほど白）
混同行列           Blues（単色の量的表現）
学習曲線           系列色の実線＋薄い背景（損失=青、精度=緑）
================== ==============================================

選択ピクセルは強度マップの **上に重ねて** 表示し、どの位置が選ばれたかを
文脈で分かるようにする。学習曲線は per-batch の生データを太線で描く
（移動平均は重ねない）。

生成されるファイル
------------------
========================================= ==========================
ファイル                                  生成タイミング
========================================= ==========================
``selected_pixels.png`` / ``.html``       Epoch 1 終了時
``training_curves.png`` / ``.html``       学習・評価完了後
``confusion_matrix.png`` / ``.html``      学習・評価完了後
``W_phase_final.pth``                     学習・評価完了後
``W_phase_final.png`` / ``.html``         学習・評価完了後（虹色）
``W_phase_final_gray.png`` / ``.html``    学習・評価完了後（白黒）
========================================= ==========================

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

# クラス別のマーカー色（強度マップ上でも視認できる高コントラスト色）
CLASS_COLORS = ["#ef4444", "#0059ff", "#f59e0b", "#a855f7",
                "#ec4899", "#10b981", "#6366f1", "#f97316"]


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


def _pixels_to_coords(pixel_indices):
    """フラットな画素インデックスを (row, col) の配列に変換する。"""
    idx = _to_numpy(pixel_indices)
    return idx // config.CCD_SIZE, idx % config.CCD_SIZE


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

def save_pixel_selection(class_pixels, mean_maps):
    """クラスごとの平均強度マップに、選択されたピクセルを重ねて表示する。

    クラスごとに1パネルを作り、下層に平均強度ヒートマップ（白黒）、
    上層に選択ピクセルを白枠付きの色付き四角で描く。
    全パネルで ``zmin`` / ``zmax`` を共有するため、クラス間の明るさを
    直接比較できる。

    Args:
        class_pixels (list[torch.Tensor]): クラスごとの画素インデックス。
        mean_maps (torch.Tensor): クラスごとの平均強度
            ``(NUM_CLASSES, CCD_SIZE, CCD_SIZE)``。

    Note:
        ``selected_pixels.png`` / ``.html`` を生成する
        （``360 × NUM_CLASSES + 120`` × 460 px）。

        図の下部にクラス色の凡例を表示する。学習曲線と異なり凡例を残すのは、
        どの色がどのクラスかを示す唯一の手段のため。

        画像の慣習に合わせて行0を上に表示し（``autorange="reversed"``）、
        縦横比を1:1に固定して画素が正方形に見えるようにしている。
    """
    n = config.NUM_CLASSES
    mean_maps = _to_numpy(mean_maps)
    zmin, zmax = float(mean_maps.min()), float(mean_maps.max())

    fig = make_subplots(
        rows=1, cols=n, horizontal_spacing=0.06,
        subplot_titles=[f"Class {c} — selected {config.PIXELS_PER_CLASS}px" for c in range(n)],
    )

    for c in range(n):
        fig.add_trace(
            go.Heatmap(z=mean_maps[c], colorscale="Greys", reversescale=True,  # 明るいほど白
                       zmin=zmin, zmax=zmax, showscale=(c == n - 1),
                       colorbar=_colorbar("intensity"),
                       hovertemplate="row %{y}<br>col %{x}<br>intensity %{z:.2f}<extra></extra>"),
            row=1, col=c + 1,
        )
        rows, cols = _pixels_to_coords(class_pixels[c])
        fig.add_trace(
            go.Scatter(x=cols, y=rows, mode="markers", name=f"Class {c}",
                       marker=dict(color=CLASS_COLORS[c % len(CLASS_COLORS)], size=9,
                                   symbol="square",
                                   line=dict(color="white", width=1.2)),
                       hovertemplate=f"Class {c}<br>row %{{y}}<br>col %{{x}}<extra></extra>"),
            row=1, col=c + 1,
        )

    # 画像の向き（行0を上）に合わせ、正方形のアスペクト比にする
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1,
                    showgrid=False, showticklabels=False, zeroline=False)
    fig.update_xaxes(showgrid=False, showticklabels=False, zeroline=False)

    _apply_layout(fig, "Pixel selection result", height=460, width=360 * n + 120)
    for annotation in fig.layout.annotations:
        annotation.font.update(size=14, color=INK)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.12,
                                  xanchor="center", x=0.5))
    _save(fig, "selected_pixels")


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
