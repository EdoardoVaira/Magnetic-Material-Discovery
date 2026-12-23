"""Multi-metric comparison of Fe6Co2Ge against established permanent magnets.

Reference values for the comparison magnets are textbook / handbook numbers
(Coey, "Magnetism and Magnetic Materials", 2010; Skomski & Coey reviews).
Fe6Co2Ge values from this work:
  GNN prediction: runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/top30_low_cost.csv
  DFT:            validation/fe6co2ge_mae_qe/RESULT.md
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np


OUT_DIR = Path(__file__).resolve().parents[3] / "docs" / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def figure_magnet_comparison():
    materials = [
        # name,         K1 (MJ/m^3), μ0 M_s (T), Tc (K), κ,    category
        ("α-Fe",            0.05,      2.22,    1043,   0.12, "soft / reference"),
        ("BaFe₁₂O₁₉",      0.40,      0.48,    720,    1.35, "rare-earth-free"),
        ("L1₀-FeNi",       1.0,       1.60,    820,    0.62, "rare-earth-free"),
        ("Sm₂Co₁₇",        3.3,       1.25,    1100,   1.45, "rare-earth"),
        ("Nd₂Fe₁₄B",       4.9,       1.61,    588,    1.54, "rare-earth (workhorse)"),
        ("SmCo₅",           17.0,      1.07,    1020,   4.40, "rare-earth (champion)"),
        ("Fe₆Co₂Ge*",      15.93,     1.92,    459,    2.33, "this work"),
    ]

    metric_specs = [
        ("Anisotropy  K₁  (MJ / m³)",          1, 0, 20,   "holds magnetization vs. demag fields"),
        ("Saturation  μ₀M_s  (T)",             2, 0, 2.5,  "flux per volume — strength per size"),
        ("Curie temperature  T_c  (K)",        3, 0, 1200, "must exceed operating temperature"),
        ("Hardness  κ = √(K₁/μ₀M_s²)",         4, 0, 5,    "κ > 1 → 'hard' magnet"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6), sharey=True,
                             gridspec_kw={"wspace": 0.10})

    names = [m[0] for m in materials]
    y = np.arange(len(materials))

    for ax, (xlabel, col_idx, xmin, xmax, sub) in zip(axes, metric_specs):
        vals = [m[col_idx] for m in materials]
        colors = []
        for m in materials:
            cat = m[5]
            if "this work" in cat:
                colors.append(WARN)
            elif "rare-earth" in cat and "free" not in cat:
                colors.append(ACCENT_LIGHT)
            elif "rare-earth-free" in cat:
                colors.append(NEUTRAL)
            else:
                colors.append("#cbd5dc")

        bars = ax.barh(y, vals, color=colors, edgecolor="none", height=0.66)

        for bar, v, m in zip(bars, vals, materials):
            this_work = "this work" in m[5]
            txt = f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax.text(v + (xmax - xmin) * 0.018,
                    bar.get_y() + bar.get_height() / 2,
                    txt,
                    ha="left", va="center",
                    fontsize=10.5, fontweight="700" if this_work else "600",
                    color=WARN if this_work else INK)

        ax.set_xlim(xmin, xmax)
        ax.set_xlabel(xlabel, fontsize=10.5, labelpad=6)
        ax.xaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=9.5)

        # Highlight this-work row
        for i, m in enumerate(materials):
            if "this work" in m[5]:
                ax.axhspan(i - 0.40, i + 0.40,
                           color="#fdf6ee", zorder=0)

        # Sub-caption (above the x-label so nothing overlaps)
        ax.text(0.5, 1.02, sub,
                fontsize=9.5, color=MUTED, style="italic",
                ha="center", va="bottom", transform=ax.transAxes)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=11.5)

    fig.suptitle("Fe₆Co₂Ge vs established permanent magnets — four key metrics",
                 fontsize=16, fontweight="bold", y=1.08)
    fig.text(0.01, -0.05,
             "* Fe₆Co₂Ge: K₁ from first-pass force-theorem DFT, M_s from DFT moment + GNoME cell volume, "
             "T_c from GNN prediction (DFT T_c is future work). κ derived from K₁ and M_s. "
             "Reference values: textbook handbook (Coey 2010, Skomski & Coey 2014).",
             fontsize=8.5, color=MUTED, style="italic")

    save(fig, "23_magnet_full_comparison.png")


if __name__ == "__main__":
    figure_magnet_comparison()
