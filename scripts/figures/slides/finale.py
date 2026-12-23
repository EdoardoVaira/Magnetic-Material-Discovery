"""Generate the finale slide — single image tying the full pipeline to Fe6Co2Ge."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch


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
GOLD = "#b8860b"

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


def _round_box(ax, x, y, w, h, *, fill, edge=None, lw=1.2):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.003,rounding_size=0.014",
                         facecolor=fill, edgecolor=edge or "none",
                         linewidth=lw, transform=ax.transAxes)
    ax.add_patch(box)
    return box


def figure_finale():
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # TOP TITLE
    # =========================================================================
    ax.text(0.50, 0.965, "End-to-end magnetic-materials discovery — recap",
            fontsize=14, color=MUTED, style="italic",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, 0.925,
            "From four public databases to one DFT-validated rare-earth-free candidate",
            fontsize=20, fontweight="bold", color=INK,
            ha="center", va="center", transform=ax.transAxes)

    # =========================================================================
    # PIPELINE COUNTER STRIP
    # =========================================================================
    counters = [
        ("4",        "data\nsources",        "MP · JARVIS\nMAGNDATA · NEMAD", NEUTRAL),
        ("198,569",  "crystals\ntrained on", "merged + cleaned\nmasked multitask",   ACCENT_LIGHT),
        ("87.5%",    "ordering\naccuracy",   "0.95 F1 on NM\n0.82 F1 on FM",          ACCENT),
        ("406,873",  "GNoME structures\nscreened",     "60% NM / 23% FM\n14% FiM / 2% AFM",    ACCENT),
        ("3 → 1",    "validated by DFT\n→ lead candidate", "Fe₂Co  VFe₁₅\nFe₆Co₂Ge ★",      WARN),
    ]
    n = len(counters)
    y0, h = 0.71, 0.16
    gap = 0.012
    box_w = (1.0 - 2 * 0.015 - (n - 1) * gap) / n

    for i, (big, label, sub, color) in enumerate(counters):
        x = 0.015 + i * (box_w + gap)
        _round_box(ax, x, y0, box_w, h, fill=color, edge="none")
        ax.text(x + box_w / 2, y0 + h * 0.70, big,
                fontsize=26, fontweight="bold", color="white",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + box_w / 2, y0 + h * 0.36, label,
                fontsize=11, fontweight="700", color="white",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + box_w / 2, y0 + h * 0.13, sub,
                fontsize=9, color="white", style="italic",
                ha="center", va="center", transform=ax.transAxes)
        if i < n - 1:
            ax.annotate("",
                        xy=(x + box_w + gap - 0.001, y0 + h / 2),
                        xytext=(x + box_w + 0.001, y0 + h / 2),
                        xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>",
                                        color=MUTED, lw=1.5))

    # =========================================================================
    # HERO CARD — Fe6Co2Ge result
    # =========================================================================
    hero_y, hero_h = 0.24, 0.42
    # Outer frame
    _round_box(ax, 0.015, hero_y, 0.97, hero_h, fill=INK, edge="none")

    # Top ribbon
    ax.text(0.50, hero_y + hero_h * 0.91, "★ LEAD CANDIDATE",
            fontsize=12, fontweight="700", color=GOLD,
            ha="center", va="center", transform=ax.transAxes,
            bbox=dict(facecolor="white", edgecolor=GOLD,
                      boxstyle="round,pad=0.4", linewidth=1.6))

    # Formula
    ax.text(0.50, hero_y + hero_h * 0.74, "Fe₆Co₂Ge",
            fontsize=44, fontweight="bold", color="white",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, hero_y + hero_h * 0.61,
            "trigonal P3m1  ·  9 atoms / unit cell  ·  rare-earth-free",
            fontsize=12, color="#cbd5dc",
            ha="center", va="center", transform=ax.transAxes)

    # Three result tiles inside hero
    tile_y = hero_y + hero_h * 0.10
    tile_h = hero_h * 0.42
    tile_gap = 0.012
    tile_w = (0.97 - 0.04 - 2 * tile_gap) / 3
    tiles = [
        ("MAGNETIC GROUND STATE",
         "FM",
         "DFT confirms",
         "NM is 423 meV/atom worse",
         OK),
        ("MAGNETOCRYSTALLINE ANISOTROPY",
         "+15.93 MJ/m³",
         "easy axis [001]",
         "first-pass force-theorem result",
         WARN),
        ("CURIE TEMPERATURE",
         "~ 459 K",
         "model prediction",
         "room-temperature magnet regime",
         ACCENT_LIGHT),
    ]
    for i, (header, big, mid, sub, color) in enumerate(tiles):
        x = 0.035 + i * (tile_w + tile_gap)
        _round_box(ax, x, tile_y, tile_w, tile_h, fill="white", edge="none")
        # Top accent strip
        ax.add_patch(plt.Rectangle((x, tile_y + tile_h - 0.012),
                                    tile_w, 0.012,
                                    facecolor=color, edgecolor="none",
                                    transform=ax.transAxes))
        ax.text(x + tile_w / 2, tile_y + tile_h * 0.83, header,
                fontsize=9.5, fontweight="700", color=color,
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + tile_w / 2, tile_y + tile_h * 0.50, big,
                fontsize=26, fontweight="bold", color=INK,
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + tile_w / 2, tile_y + tile_h * 0.25, mid,
                fontsize=11, fontweight="700", color=INK,
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + tile_w / 2, tile_y + tile_h * 0.10, sub,
                fontsize=9.5, color=MUTED, style="italic",
                ha="center", va="center", transform=ax.transAxes)

    # =========================================================================
    # BOTTOM BAND — what this means
    # =========================================================================
    bottom_items = [
        ("✓",
         "Pipeline works end-to-end",
         "Crystal → GNN → DFT → real\nanisotropy number, repeatable.",
         OK),
        ("★",
         "K₁ in the rare-earth range",
         "+15.9 MJ/m³ sits near SmCo₅,\nwithout any rare-earth element.",
         WARN),
        ("⚠",
         "First-pass — needs follow-up",
         "Pending: relaxation, SOC\nconvergence, finite-T MAE.",
         MUTED),
    ]
    bb_y, bb_h = 0.04, 0.17
    bb_gap = 0.015
    bb_w = (1.0 - 2 * 0.015 - (len(bottom_items) - 1) * bb_gap) / len(bottom_items)
    for i, (icon, title, body, color) in enumerate(bottom_items):
        x = 0.015 + i * (bb_w + bb_gap)
        _round_box(ax, x, bb_y, bb_w, bb_h, fill="#f7fafc", edge=GRID, lw=1.0)
        ax.text(x + 0.018, bb_y + bb_h * 0.78, icon,
                fontsize=20, fontweight="bold", color=color,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(x + 0.048, bb_y + bb_h * 0.78, title,
                fontsize=11.5, fontweight="700", color=INK,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(x + 0.018, bb_y + bb_h * 0.32, body,
                fontsize=9.5, color=MUTED,
                ha="left", va="center", transform=ax.transAxes)

    save(fig, "22_finale.png")


if __name__ == "__main__":
    figure_finale()
