"""Generate a paper-ready ordering confusion matrix figure."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

_CACHE_ROOT = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "magnets-mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "magnets-xdg-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[3]
METRICS_PATH = ROOT / "runs" / "full_clean_v2_uncertainty_ordering" / "metrics.json"
OUT_DIR = ROOT / "paper" / "figures"

INK = "#17202A"
MUTED = "#52616F"
GRID = "#E6EDF3"
TEAL = "#176C72"
TEAL_DARK = "#0E4F58"
AMBER = "#B9771E"
BACKGROUND = "#FFFFFF"


def load_confusion() -> tuple[list[str], np.ndarray, dict[str, float]]:
    metrics = json.loads(METRICS_PATH.read_text())
    classes = metrics["class_names"]
    cm = np.asarray(metrics["test_report"]["ordering"]["confusion_matrix"], dtype=float)
    summary = metrics["test_report"]["ordering"]["metrics"]
    return classes, cm, summary


def blend_with_white(hex_color: str, strength: float) -> tuple[float, float, float]:
    rgb = np.array(mpl.colors.to_rgb(hex_color))
    white = np.array([1.0, 1.0, 1.0])
    return tuple(white * (1.0 - strength) + rgb * strength)


def cell_color(value: float, is_diagonal: bool) -> tuple[float, float, float]:
    if is_diagonal:
        strength = 0.18 + 0.82 * value
        return blend_with_white(TEAL_DARK, strength)
    strength = min(0.62, 0.08 + 1.15 * value)
    return blend_with_white(AMBER, strength)


def make_figure() -> None:
    classes, cm, summary = load_confusion()
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    supports = cm.sum(axis=1).astype(int)

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "figure.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(5.4, 4.35), dpi=240)
    ax = fig.add_axes([0.18, 0.13, 0.72, 0.72])
    ax.set_xlim(-0.5, len(classes) - 0.5)
    ax.set_ylim(len(classes) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_facecolor(BACKGROUND)

    # Draw cells manually so the matrix has clean gutters and rounded corners.
    for i in range(len(classes)):
        for j in range(len(classes)):
            value = float(cm_norm[i, j])
            count = int(cm[i, j])
            is_diagonal = i == j
            face = cell_color(value, is_diagonal)
            edge = AMBER if (i, j) in {(1, 2), (2, 1)} else "white"
            lw = 1.8 if (i, j) in {(1, 2), (2, 1)} else 1.25
            patch = FancyBboxPatch(
                (j - 0.455, i - 0.455),
                0.91,
                0.91,
                boxstyle="round,pad=0,rounding_size=0.035",
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
            )
            ax.add_patch(patch)

            luminance = np.dot(mpl.colors.to_rgb(face), [0.299, 0.587, 0.114])
            text_color = "white" if luminance < 0.47 else INK
            count_color = "#EAF3F2" if luminance < 0.47 else MUTED

            ax.text(
                j,
                i - 0.09,
                f"{100.0 * value:.1f}%",
                ha="center",
                va="center",
                fontsize=10.6,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                j,
                i + 0.18,
                f"{count:,.0f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color=count_color,
            )

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, fontsize=9.7, fontweight="bold", color=INK)
    ax.set_yticklabels(
        [f"{cls}\n$n={support:,}$" for cls, support in zip(classes, supports)],
        fontsize=8.8,
        color=INK,
    )
    ax.tick_params(axis="both", length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Predicted ordering", fontsize=9.6, color=MUTED, labelpad=10)
    ax.set_ylabel("True ordering", fontsize=9.6, color=MUTED, labelpad=18)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "ordering_confusion_matrix.pdf"
    png_path = OUT_DIR / "ordering_confusion_matrix.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=360)
    plt.close(fig)
    print(f"wrote {pdf_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    make_figure()
