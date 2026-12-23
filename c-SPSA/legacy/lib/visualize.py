"""ピクセル選択結果・推論結果の可視化。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from . import config
from .optics import phase_constraint_ste


def save_pixel_selection_result(pixels, mean_maps, n_pixels_per_class,
                                 title_suffix, score_map=None,
                                 selected_coords=None, min_dist=None):
    """
    ピクセル選択結果の可視化・保存（4方式共通）。
    fisher_dispersed モード時は score_map と選択分布を追加で描画する。
    """
    num_classes = config.num_classes
    ccd_size    = config.CCD_SIZE

    n_extra = (1 if score_map is not None else 0) \
            + (1 if selected_coords is not None else 0)
    n_cols  = num_classes + 1 + n_extra
    fig, axes = plt.subplots(1, n_cols, figsize=(4*n_cols, 4))

    for c in range(num_classes):
        axes[c].imshow(mean_maps[c].cpu().numpy(), cmap='jet')
        axes[c].set_title(f'class{c} ({title_suffix})', fontsize=12)
        axes[c].axis('off')

    sel_map = torch.zeros(ccd_size * ccd_size)
    for c in range(num_classes):
        sel_map[pixels[c].cpu()] = c + 1
    axes[num_classes].imshow(
        sel_map.reshape(ccd_size, ccd_size).numpy(), cmap='tab10', vmin=0, vmax=9)
    axes[num_classes].set_title(
        f'Class-exclusive pixels\n({n_pixels_per_class}/class)\n[{title_suffix}]',
        fontsize=12)
    axes[num_classes].axis('off')

    col_ptr = num_classes + 1

    # Fisherスコアマップ
    if score_map is not None:
        im_f = axes[col_ptr].imshow(score_map, cmap='hot')
        axes[col_ptr].set_title('Fisher Score Map', fontsize=12)
        axes[col_ptr].axis('off')
        plt.colorbar(im_f, ax=axes[col_ptr], fraction=0.046, pad=0.04)
        col_ptr += 1

    # [案1] 選択ピクセルの空間分布（クラス別散布図）
    if selected_coords is not None:
        colors = ['red', 'blue', 'green', 'orange',
                  'purple', 'cyan', 'magenta', 'yellow']
        dist_img = np.zeros((ccd_size, ccd_size, 3))
        for c in range(num_classes):
            col = matplotlib.colors.to_rgb(colors[c % len(colors)])
            for (r, cc) in selected_coords[c]:
                dist_img[r, cc] = col
        axes[col_ptr].imshow(dist_img)
        md_str = f"min_dist={min_dist}" if min_dist is not None else ""
        axes[col_ptr].set_title(f'Dispersed Selection\n[{md_str}]', fontsize=12)
        axes[col_ptr].axis('off')

    plt.suptitle(f'Pixel Selection: {title_suffix}', fontsize=13)
    plt.tight_layout()
    fname = f'selected_pixels_map_{title_suffix}.png'
    plt.savefig(fname, dpi=150)
    plt.close()

    save_dict = {f'class_{c}': pixels[c].cpu().numpy() for c in range(num_classes)}
    np.save(f'selected_pixels_{title_suffix}.npy', save_dict)
    print(f"    {fname} / selected_pixels_{title_suffix}.npy 保存完了")
    n_selected = sum(len(px) for px in pixels)
    print(f"    総選択ピクセル数: {n_selected} / {ccd_size*ccd_size}")


def plot_intensity_distributions(test_x, test_y, optical, W_phase, class_pixels,
                                  classes_to_use, class_names, accuracy):
    num_classes = config.num_classes
    ccd_size    = config.CCD_SIZE
    pixel_select_mode = config.PIXEL_SELECT_MODE

    fig, axes = plt.subplots(1, num_classes, figsize=(4*num_classes, 4))
    with torch.no_grad():
        for ax, c, name in zip(axes, classes_to_use, class_names):
            idx     = (test_y == c).nonzero(as_tuple=True)[0][0].item()
            phi_slm = (test_x[idx:idx+1] + phase_constraint_ste(W_phase)).squeeze(1)
            I       = optical.get_intensity(phi_slm)[0].cpu().numpy()
            im      = ax.imshow(I, cmap='jet')
            if class_pixels is not None:
                overlay    = np.zeros((ccd_size, ccd_size))
                px_np      = class_pixels[c].cpu().numpy()
                rows, cols = np.unravel_index(px_np, (ccd_size, ccd_size))
                overlay[rows, cols] = 1.0
                ax.imshow(overlay, cmap='Greys', alpha=0.4)
            ax.set_title(f'{name}', fontsize=14, fontweight='bold')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle(f'Intensity + Selected Pixels [{pixel_select_mode}+dispersed] '
                 f'(Acc: {accuracy:.2f}%)',
                 fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f'intensity_distributions_test_{pixel_select_mode}.png',
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(all_labels, all_preds, task, classes_to_use, class_names, accuracy):
    pixel_select_mode = config.PIXEL_SELECT_MODE
    cm  = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im, ax=ax)
    ticks = np.arange(len(classes_to_use))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, fontsize=16)
    ax.set_yticklabels(class_names, fontsize=16)
    ax.set_xlabel('Predicted Label', fontsize=18)
    ax.set_ylabel('True Label', fontsize=18)
    ax.set_title(f'Confusion Matrix [{task}] [{pixel_select_mode}+dispersed] '
                 f'(Accuracy: {accuracy:.2f}%)', fontsize=20)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=18,
                    color="white" if cm[i,j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{pixel_select_mode}.png', dpi=300)
    plt.close()


def plot_training_curves(loss_history, acc_history, completed_epochs, rebuild_log):
    pixel_select_mode = config.PIXEL_SELECT_MODE
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    window = min(50, max(1, len(loss_history) // 10))
    ax1.plot(loss_history, alpha=0.4, label='Per-batch Loss')
    if window > 1:
        ax1.plot(range(window-1, len(loss_history)),
                 np.convolve(loss_history, np.ones(window)/window, mode='valid'),
                 'r-', label=f'Smoothed (w={window})')
    ax1.set(xlabel='Step', ylabel='Loss',
            title=f'Training Loss [{pixel_select_mode}+dispersed]')
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(acc_history, alpha=0.4, label='Per-batch Acc')
    if window > 1:
        ax2.plot(range(window-1, len(acc_history)),
                 np.convolve(acc_history, np.ones(window)/window, mode='valid'),
                 'r-', label=f'Smoothed (w={window})')
    ax2.axhline(y=95, color='g', linestyle='--', label='Target 95%')

    steps_per_epoch = len(loss_history) // max(completed_epochs, 1)
    for rb_ep in rebuild_log:
        rb_step = rb_ep * steps_per_epoch
        ax1.axvline(x=rb_step, color='orange', linestyle=':', alpha=0.7,
                    label='Cluster rebuild' if rb_ep == rebuild_log[0] else '')
        ax2.axvline(x=rb_step, color='orange', linestyle=':', alpha=0.7,
                    label='Cluster rebuild' if rb_ep == rebuild_log[0] else '')

    ax2.set(xlabel='Step', ylabel='Accuracy (%)',
            title=f'Training Accuracy [{pixel_select_mode}+dispersed]')
    ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'training_curves_{pixel_select_mode}.png', dpi=300)
    plt.close()
