"""Generate slide-ready PNGs summarizing model test-set results.

Numbers are taken from runs/full_clean_v2_uncertainty_ordering/metrics.json
(2026-03-29 frozen result).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np


OUT_DIR = Path(__file__).resolve().parents[3] / "docs" / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Palette tuned for projectors: high-contrast on white, no neon.
INK = "#1f2933"
MUTED = "#52606d"
GRID = "#e4e7eb"
ACCENT = "#0b7285"
ACCENT_LIGHT = "#5fb3c0"
WARN = "#c9462c"
OK = "#2b8a3e"
NEUTRAL = "#8c9aa6"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    out = OUT_DIR / name
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# 1. Headline scorecard
# ---------------------------------------------------------------------------

def figure_headline():
    # Two rows: classification on top, regression on bottom.
    metrics = [
        # row 0
        ("Ordering accuracy",   "87.5%",   "4-class — NM / FM / FiM / AFM", 0),
        ("Is-magnetic accuracy","94.3%",   "binary classification",          0),
        ("Transition temp. MAE","63 K",    "Curie / Néel",                   0),
        # row 1
        ("E_hull MAE",          "40 meV",  "per atom — stability",           1),
        ("Formation E MAE",     "67 meV",  "per atom — bond strength",       1),
        ("Band gap MAE",        "0.20 eV", "electronic",                     1),
        ("Moment MAE",          "0.053 μB","per atom — magnetism",          1),
    ]
    # Lay out: row 0 has 3 cards, row 1 has 4 cards.
    rows = {0: [], 1: []}
    for m in metrics:
        rows[m[3]].append(m)

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    row_top = {0: (0.55, 0.95), 1: (0.05, 0.45)}

    for row_idx, items in rows.items():
        n = len(items)
        gap = 0.012
        card_w = (1.0 - gap * (n + 1)) / n
        y0, y1 = row_top[row_idx]
        for i, (label, value, sub, _) in enumerate(items):
            x = gap + i * (card_w + gap)
            ax.add_patch(plt.Rectangle((x, y0), card_w, y1 - y0,
                                        facecolor="#f7fafc", edgecolor=GRID,
                                        linewidth=1.2, transform=ax.transAxes))
            cx = x + card_w / 2
            ax.text(cx, y0 + (y1 - y0) * 0.66, value,
                    fontsize=24, fontweight="bold", color=ACCENT,
                    ha="center", va="center", transform=ax.transAxes)
            ax.text(cx, y0 + (y1 - y0) * 0.34, label,
                    fontsize=11.5, fontweight="600", color=INK,
                    ha="center", va="center", transform=ax.transAxes)
            ax.text(cx, y0 + (y1 - y0) * 0.16, sub,
                    fontsize=9.5, color=MUTED,
                    ha="center", va="center", transform=ax.transAxes)

    # Row labels at the far left.
    ax.text(0.005, 0.75, "Classification",
            fontsize=10, color=MUTED, fontweight="600",
            ha="left", va="center", rotation=90, transform=ax.transAxes)
    ax.text(0.005, 0.25, "Regression",
            fontsize=10, color=MUTED, fontweight="600",
            ha="left", va="center", rotation=90, transform=ax.transAxes)

    ax.text(0.5, 1.02, "Held-out test set — 19,857 crystals",
            fontsize=11, color=MUTED, ha="center", va="bottom",
            transform=ax.transAxes)
    save(fig, "01_headline.png")


# ---------------------------------------------------------------------------
# 2. Regression MAE bar chart
# ---------------------------------------------------------------------------

def figure_regression():
    items = [
        ("Energy above hull",         0.040,  0.085, "eV/atom",  "≈ stability threshold (~0.05)"),
        ("Formation energy / atom",   0.067,  0.103, "eV/atom",  "bond energies span 1–10 eV"),
        ("Band gap",                  0.20,   0.44,  "eV",       "gaps span 0–6 eV"),
        ("Magnetic moment / atom",    0.053,  0.17,  "μB/atom", "Fe ≈ 2.2 μB/atom"),
        ("Per-site moments",          0.072,  0.43,  "μB/atom", "per-atom resolution"),
        ("Transition temperature",    63.34,  109.9, "K",        "only 0.24% labels available"),
    ]
    n = len(items)
    fig, ax = plt.subplots(figsize=(11, 5.6))

    labels = [it[0] for it in items]
    maes = [it[1] for it in items]
    rmses = [it[2] for it in items]
    units = [it[3] for it in items]
    notes = [it[4] for it in items]

    y = np.arange(n)
    # Normalize bar lengths by RMSE so the bars are comparable visually,
    # but show real numeric values at the tips.
    bar_scale = [m / r for m, r in zip(maes, rmses)]

    for i, (lbl, mae, rmse, unit, note) in enumerate(items):
        ax.barh(i, 1.0, height=0.55, color=GRID, edgecolor="none")
        ax.barh(i, bar_scale[i], height=0.55, color=ACCENT, edgecolor="none")
        ax.text(bar_scale[i] + 0.015, i,
                f"MAE = {mae:.3g} {unit}",
                va="center", ha="left", fontsize=11, fontweight="600", color=INK)
        ax.text(1.0 + 0.015, i + 0.18,
                f"RMSE = {rmse:.3g} {unit}",
                va="center", ha="left", fontsize=10, color=MUTED)
        ax.text(1.0 + 0.015, i - 0.20,
                note,
                va="center", ha="left", fontsize=9, color=MUTED, style="italic")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, 1.55)
    ax.set_xlabel("")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Regression test-set performance",
                 fontsize=15, fontweight="bold", pad=14, loc="left")
    ax.text(0, -0.10, "Bar fill = MAE / RMSE ratio (smaller fill = tighter error distribution).",
            fontsize=9.5, color=MUTED, transform=ax.transAxes)
    save(fig, "02_regression.png")


# ---------------------------------------------------------------------------
# 3. Confusion matrix
# ---------------------------------------------------------------------------

def figure_confusion():
    classes = ["NM", "FM", "FiM", "AFM"]
    cm = np.array([
        [9337,  465,   82,   24],
        [ 295, 4174,  361,  240],
        [  22,  338,  766,   31],
        [  17,  165,   14,  124],
    ], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "teal_white", ["#ffffff", ACCENT_LIGHT, ACCENT])
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1, aspect="equal")

    for i in range(4):
        for j in range(4):
            count = int(cm[i, j])
            pct = cm_norm[i, j]
            txt_color = "white" if pct > 0.55 else INK
            ax.text(j, i - 0.10, f"{pct*100:.1f}%",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold", color=txt_color)
            ax.text(j, i + 0.18, f"n = {count:,}",
                    ha="center", va="center",
                    fontsize=10, color=txt_color)

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(classes, fontsize=12, fontweight="600")
    ax.set_yticklabels(classes, fontsize=12, fontweight="600")
    ax.set_xlabel("Predicted ordering", fontsize=12, labelpad=10)
    ax.set_ylabel("True ordering", fontsize=12, labelpad=10)
    ax.set_title("Ordering confusion matrix (row-normalized)",
                 fontsize=15, fontweight="bold", pad=14, loc="left")
    ax.tick_params(axis="both", length=0)

    # Subtle grid between cells.
    for k in range(5):
        ax.axhline(k - 0.5, color="white", linewidth=2)
        ax.axvline(k - 0.5, color="white", linewidth=2)
    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Fraction of true class", fontsize=10, color=MUTED)
    cbar.ax.tick_params(labelsize=9, color=MUTED)
    cbar.outline.set_visible(False)

    save(fig, "03_confusion.png")


# ---------------------------------------------------------------------------
# 4. Per-class precision / recall / F1
# ---------------------------------------------------------------------------

def figure_per_class():
    classes = ["NM", "FM", "FiM", "AFM"]
    precision = [0.965, 0.812, 0.626, 0.296]
    recall    = [0.942, 0.823, 0.662, 0.388]
    f1        = [0.954, 0.817, 0.644, 0.336]
    support   = [9908, 5070, 1157, 320]

    x = np.arange(len(classes))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10, 5.4))

    bars_p = ax.bar(x - w, precision, width=w, color=ACCENT_LIGHT,
                    edgecolor="none", label="Precision")
    bars_r = ax.bar(x,     recall,    width=w, color=ACCENT,
                    edgecolor="none", label="Recall")
    bars_f = ax.bar(x + w, f1,        width=w, color=INK,
                    edgecolor="none", label="F1")

    for bars, vals in [(bars_p, precision), (bars_r, recall), (bars_f, f1)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.018,
                    f"{v:.2f}",
                    ha="center", va="bottom",
                    fontsize=9.5, fontweight="600", color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n = {s:,})" for c, s in zip(classes, support)],
                       fontsize=11)
    ax.set_ylim(0, 1.10)
    ax.set_yticks(np.linspace(0, 1.0, 6))
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.linspace(0, 1.0, 6)],
                       fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(GRID)
    ax.legend(loc="upper right", frameon=False, ncol=3, fontsize=10.5,
              bbox_to_anchor=(1.0, 1.08))
    ax.set_title("Per-class ordering performance",
                 fontsize=15, fontweight="bold", pad=18, loc="left")
    save(fig, "04_per_class.png")


# ---------------------------------------------------------------------------
# 5. Dataset coverage (context for the results)
# ---------------------------------------------------------------------------

def figure_coverage():
    targets = [
        ("Energy above hull",     0.9977),
        ("Formation energy",      0.9977),
        ("Band gap",              0.9977),
        ("Moment per atom",       0.9937),
        ("Ordering",              0.8327),
        ("Per-site moments",      0.8205),
        ("Transition temperature",0.0024),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(targets))
    labels = [t[0] for t in targets]
    fracs = [t[1] for t in targets]
    colors = [ACCENT if f > 0.5 else WARN for f in fracs]

    ax.barh(y, [1.0] * len(y), color=GRID, edgecolor="none", height=0.6)
    ax.barh(y, fracs, color=colors, edgecolor="none", height=0.6)
    for i, f in enumerate(fracs):
        ax.text(min(f, 1.0) + 0.012, i, f"{f*100:.2f}%",
                va="center", ha="left", fontsize=10.5, fontweight="600",
                color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Training-data label coverage (198,569 crystals)",
                 fontsize=14, fontweight="bold", pad=12, loc="left")
    ax.text(0, -0.13,
            "Transition temperature has just 477 trusted labels — that explains the 63 K MAE.",
            fontsize=9.5, color=MUTED, transform=ax.transAxes, style="italic")
    save(fig, "05_coverage.png")


if __name__ == "__main__":
    figure_headline()
    figure_regression()
    figure_confusion()
    figure_per_class()
    figure_coverage()
