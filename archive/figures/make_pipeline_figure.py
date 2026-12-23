"""Generate the headline pipeline figure for the paper.

Renders a five-stage horizontal pipeline:
  Unified Dataset -> Multitask GNN -> GNoME Screening -> DFT Validation -> Lead Candidate

Each stage is a compact panel with a short description, a restrained visual
motif, and one key metric. Output: paper/figures/pipeline.{pdf,png}.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Keep command-line rendering clean on headless systems and sandboxes.
_CACHE_ROOT = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "magnets-mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "magnets-xdg-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Helvetica Neue",
            "Helvetica",
            "Arial",
            "DejaVu Sans",
        ],
        "mathtext.fontset": "cm",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

# Muted, print-friendly progression across the pipeline.
STAGE_COLORS = ["#2F5F8F", "#287D7A", "#3E7F4F", "#B9771E", "#A33C3C"]
STAGE_FILL_ALPHA = 0.045
STAGE_PILL_ALPHA = 0.115
CARD_FACE = "#FFFFFF"
TEXT_DARK = "#1A202C"
TEXT_GREY = "#4A5568"
TEXT_LIGHT = "#718096"
ARROW_COLOR = "#94A3B8"


# ---------------------------------------------------------------------------
# Stage content
# ---------------------------------------------------------------------------

STAGES = [
    {
        "title": "Dataset",
        "desc": "MP + JARVIS + MAGNDATA\nstructure deduplication\n+ $T_c/T_N$ hints",
        "metric": "198,569",
        "metric_sub": "training graphs",
        "motif": "sources",
    },
    {
        "title": "GNN",
        "desc": "equivariant message passing\nmasked multitask losses\nmagnetic heads",
        "metric": "5.08M",
        "metric_sub": "parameters",
        "motif": "graph",
    },
    {
        "title": "GNoME Screen",
        "desc": "406,873 candidate rows\nstable FM/FiM ranking\nroom-temperature filter",
        "metric": "1,279",
        "metric_sub": "room-temp-like hits",
        "motif": "funnel",
    },
    {
        "title": "DFT",
        "desc": "QE/PBEsol checks\norder + moments\nforce-theorem MAE",
        "metric": "3",
        "metric_sub": "candidates checked",
        "motif": "checks",
    },
    {
        "title": "Fe$_6$Co$_2$Ge",
        "desc": "rare-earth-free\ntrigonal $P3m1$\n$1.92~\\mu_B$/atom DFT moment",
        "metric": "15.9",
        "metric_sub": "MJ/m$^3$ MAE, [001]",
        "motif": "crystal",
    },
]


# ---------------------------------------------------------------------------
# Motifs
# ---------------------------------------------------------------------------

def draw_motif(ax, x0, y0, w, h, kind, color):
    """Draw a small visual motif inside the card body."""
    cx, cy = x0 + w / 2, y0 + h / 2

    if kind == "sources":
        # Four overlapping rounded squares (sources) merging.
        labels = ["MP", "JV", "MAG", "$T_c$"]
        offsets = [(-0.30, 0.15), (0.05, 0.18), (-0.18, -0.12), (0.18, -0.10)]
        for (dx, dy), label in zip(offsets, labels):
            box = FancyBboxPatch(
                (cx + dx - 0.20, cy + dy - 0.12),
                0.40,
                0.24,
                boxstyle="round,pad=0,rounding_size=0.05",
                linewidth=0.8,
                edgecolor=color,
                facecolor=color,
                alpha=0.35,
                zorder=4,
            )
            ax.add_patch(box)
            ax.text(
                cx + dx,
                cy + dy,
                label,
                ha="center",
                va="center",
                fontsize=4.8,
                color="white",
                fontweight="bold",
                zorder=5,
            )

    elif kind == "graph":
        # Tiny crystal graph: a few nodes with edges.
        node_xy = [
            (cx - 0.30, cy + 0.10),
            (cx, cy + 0.25),
            (cx + 0.30, cy + 0.05),
            (cx - 0.10, cy - 0.20),
            (cx + 0.20, cy - 0.22),
        ]
        edges = [(0, 1), (1, 2), (0, 3), (1, 3), (2, 4), (3, 4), (1, 4)]
        for a, b in edges:
            ax.plot(
                [node_xy[a][0], node_xy[b][0]],
                [node_xy[a][1], node_xy[b][1]],
                color=color,
                linewidth=0.9,
                alpha=0.7,
                zorder=4,
            )
        for nx, ny in node_xy:
            ax.add_patch(
                Circle(
                    (nx, ny),
                    0.07,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=5,
                )
            )

    elif kind == "funnel":
        # Inverted funnel (trapezoids stacked).
        levels = [
            (0.85, 0.65, 0.22),
            (0.65, 0.45, 0.06),
            (0.45, 0.28, -0.10),
            (0.28, 0.13, -0.24),
        ]
        for top, bot, y_off in levels:
            poly = Polygon(
                [
                    (cx - top / 2, cy + y_off + 0.07),
                    (cx + top / 2, cy + y_off + 0.07),
                    (cx + bot / 2, cy + y_off - 0.07),
                    (cx - bot / 2, cy + y_off - 0.07),
                ],
                closed=True,
                facecolor=color,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.55,
                zorder=4,
            )
            ax.add_patch(poly)

    elif kind == "checks":
        # Three compact validation checks without implying all candidates are FM.
        labels = ["order", "moment", "MAE"]
        ys = [cy + 0.24, cy, cy - 0.24]
        for y, label in zip(ys, labels):
            ax.add_patch(
                Circle(
                    (cx - 0.34, y),
                    0.075,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=1.0,
                    zorder=4,
                )
            )
            ax.plot(
                [cx - 0.37, cx - 0.34, cx - 0.29],
                [y, y - 0.035, y + 0.045],
                color=color,
                linewidth=1.0,
                solid_capstyle="round",
                zorder=5,
            )
            ax.text(
                cx - 0.19,
                y,
                label,
                ha="left",
                va="center",
                fontsize=5.4,
                color=TEXT_GREY,
                zorder=5,
            )

    elif kind == "crystal":
        # Stylized layered unit cell: stacked atom rows.
        # Layers along c-axis: alternating Fe-rich and Co/Ge mixed layers.
        layer_y = [cy + 0.25, cy + 0.08, cy - 0.09, cy - 0.26]
        compositions = [
            [("Fe", -0.22), ("Fe", 0.0), ("Fe", 0.22)],
            [("Co", -0.15), ("Ge", 0.15)],
            [("Fe", -0.22), ("Fe", 0.0), ("Fe", 0.22)],
            [("Co", -0.15), ("Fe", 0.15)],
        ]
        atom_colors = {
            "Fe": color,
            "Co": "#D4A26A",
            "Ge": "#6B7280",
        }
        for y, atoms in zip(layer_y, compositions):
            for label, dx in atoms:
                ax.add_patch(
                    Circle(
                        (cx + dx, y),
                        0.08,
                        facecolor=atom_colors[label],
                        edgecolor="white",
                        linewidth=0.8,
                        zorder=5,
                    )
                )
                ax.text(
                    cx + dx,
                    y,
                    label,
                    ha="center",
                    va="center",
                    fontsize=4.2,
                    color="white",
                    fontweight="bold",
                    zorder=6,
                )
        # subtle c-axis arrow on the right
        ax.annotate(
            "",
            xy=(x0 + w - 0.05, cy + 0.32),
            xytext=(x0 + w - 0.05, cy - 0.32),
            arrowprops=dict(arrowstyle="->", color=TEXT_LIGHT, lw=0.6),
            zorder=4,
        )
        ax.text(
            x0 + w - 0.12,
            cy + 0.34,
            "c",
            ha="right",
            va="bottom",
            fontsize=5.0,
            color=TEXT_LIGHT,
            style="italic",
            zorder=4,
        )


# ---------------------------------------------------------------------------
# Card drawing
# ---------------------------------------------------------------------------

def draw_card(ax, x, y, w, h, stage, color, index):
    # Card body (white)
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.065",
            linewidth=0,
            facecolor=CARD_FACE,
            zorder=2,
        )
    )
    # Subtle color tint over the whole card
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.065",
            linewidth=0,
            facecolor=color,
            alpha=STAGE_FILL_ALPHA,
            zorder=3,
        )
    )
    # Top color rule keeps the stages distinct without heavy fills.
    ax.add_patch(
        Rectangle(
            (x, y + h - 0.055),
            w,
            0.055,
            linewidth=0,
            facecolor=color,
            alpha=0.9,
            zorder=9,
        )
    )
    # Card border
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.065",
            linewidth=0.85,
            edgecolor=color,
            facecolor="none",
            alpha=0.48,
            zorder=10,
        )
    )

    # Stage number badge (top-left, small circle)
    badge_r = 0.115
    badge_cx, badge_cy = x + 0.19, y + h - 0.25
    ax.add_patch(
        Circle(
            (badge_cx, badge_cy),
            badge_r,
            facecolor=color,
            edgecolor="none",
            zorder=11,
        )
    )
    ax.text(
        badge_cx,
        badge_cy,
        str(index + 1),
        ha="center",
        va="center",
        fontsize=5.8,
        color="white",
        fontweight="bold",
        zorder=12,
    )
    # Title (right of badge)
    ax.text(
        x + 0.36,
        y + h - 0.25,
        stage["title"],
        ha="left",
        va="center",
        fontsize=7.4,
        color=color,
        fontweight="bold",
        zorder=12,
    )

    # Thin divider under title
    ax.plot(
        [x + 0.18, x + w - 0.18],
        [y + h - 0.49, y + h - 0.49],
        color=color,
        linewidth=0.7,
        alpha=0.24,
        zorder=11,
    )

    # Description
    ax.text(
        x + 0.22,
        y + h - 0.66,
        stage["desc"],
        ha="left",
        va="top",
        fontsize=5.6,
        color=TEXT_DARK,
        linespacing=1.26,
        zorder=12,
    )

    # Motif region: middle vertical band
    motif_top = y + h - 1.48
    motif_h = 0.92
    draw_motif(
        ax,
        x + 0.12,
        motif_top - motif_h,
        w - 0.24,
        motif_h,
        stage["motif"],
        color,
    )

    # Metric pill (bottom)
    pill_x = x + 0.17
    pill_y = y + 0.17
    pill_w = w - 0.34
    pill_h = 0.54
    ax.add_patch(
        FancyBboxPatch(
            (pill_x, pill_y),
            pill_w,
            pill_h,
            boxstyle="round,pad=0,rounding_size=0.055",
            linewidth=0,
            facecolor=color,
            alpha=STAGE_PILL_ALPHA,
            zorder=11,
        )
    )
    ax.text(
        x + w / 2,
        pill_y + pill_h - 0.135,
        stage["metric"],
        ha="center",
        va="top",
        fontsize=9.4,
        color=color,
        fontweight="bold",
        zorder=12,
    )
    ax.text(
        x + w / 2,
        pill_y + 0.08,
        stage["metric_sub"],
        ha="center",
        va="bottom",
        fontsize=5.5,
        color=TEXT_GREY,
        zorder=12,
    )


def draw_arrow(ax, x_start, x_end, y_mid):
    arrow = FancyArrowPatch(
        (x_start, y_mid),
        (x_end, y_mid),
        arrowstyle="-|>",
        mutation_scale=14,
        color=ARROW_COLOR,
        linewidth=1.3,
        zorder=5,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arrow)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    n = len(STAGES)
    canvas_w, canvas_h = 13.2, 3.95
    fig_w, fig_h = 7.0, 2.1
    card_w, card_h = 2.34, 3.18
    card_y = 0.38
    arrow_gap = 0.25
    total_w = n * card_w + (n - 1) * arrow_gap
    start_x = (canvas_w - total_w) / 2

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, canvas_w)
    ax.set_ylim(0, canvas_h)
    ax.set_aspect("equal")
    ax.axis("off")

    for i, (stage, color) in enumerate(zip(STAGES, STAGE_COLORS)):
        x = start_x + i * (card_w + arrow_gap)
        draw_card(ax, x, card_y, card_w, card_h, stage, color, i)
        if i < n - 1:
            draw_arrow(
                ax,
                x + card_w + 0.02,
                x + card_w + arrow_gap - 0.02,
                card_y + card_h / 2,
            )

    out_dir = Path(__file__).resolve().parent.parent / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "pipeline.pdf"
    png_path = out_dir / "pipeline.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    print(f"wrote {pdf_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
