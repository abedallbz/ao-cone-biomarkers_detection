"""Shared figure style (one palette for every figure in the repository)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#e24d8b"
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
METHOD_COLORS = {"U-Net (ours)": BLUE, "Classical baseline": ORANGE}
GROUP_COLORS = {"Control": BLUE, "RP": ORANGE}


def set_style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def show_image(ax, img, title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)


def overlay_matches(ax, pred, gt, pairs):
    """Correct (aqua dot), false positive (magenta x), missed (yellow ring)."""
    mp = np.zeros(len(pred), bool)
    mg = np.zeros(len(gt), bool)
    if len(pairs):
        mp[pairs[:, 0]] = True
        mg[pairs[:, 1]] = True
    if mp.any():
        ax.plot(pred[mp, 1], pred[mp, 0], "o", ms=3.2, color=AQUA, label="correct")
    if (~mp).any():
        ax.plot(pred[~mp, 1], pred[~mp, 0], "x", ms=6, mew=1.8, color=MAGENTA, label="false positive")
    if (~mg).any():
        ax.plot(gt[~mg, 1], gt[~mg, 0], "o", ms=7, mfc="none", mew=1.5, color=YELLOW, label="missed")


def scale_bar(ax, um_per_px, length_um=20, shape=(128, 128)):
    h, w = shape
    px = length_um / um_per_px
    ax.plot([w - 6 - px, w - 6], [h - 7, h - 7], color="white", lw=3, solid_capstyle="butt")
    ax.text(w - 6 - px / 2, h - 10, f"{length_um} µm", color="white", ha="center", va="bottom", fontsize=8)
