"""Generate slide-ready PNGs for the model architecture section.

Faithful to model.py (MagneticModel, MagneticBackbone, EquivariantResidualLayer).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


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
PURPLE = "#7048a8"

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


def _round_box(ax, x, y, w, h, *, fill, edge=None, lw=1.2, **kwargs):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.003,rounding_size=0.014",
                         facecolor=fill, edgecolor=edge or "none",
                         linewidth=lw, transform=ax.transAxes, **kwargs)
    ax.add_patch(box)
    return box


def _arrow(ax, x1, y1, x2, y2, *, color=NEUTRAL, lw=1.5, style="-|>"):
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                            arrowstyle=style, mutation_scale=14,
                            color=color, lw=lw, transform=ax.transAxes)
    ax.add_patch(arrow)
    return arrow


# ---------------------------------------------------------------------------
# 19. Equivariant message-passing layer schematic
# ---------------------------------------------------------------------------

def figure_equivariant_layer():
    fig, ax = plt.subplots(figsize=(15, 8.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0.02, 0.97, "Equivariant message-passing layer  (× 5 stacked)",
            fontsize=17, fontweight="bold", color=INK,
            ha="left", va="top", transform=ax.transAxes)
    ax.text(0.02, 0.93, "Each atom carries TWO states — a 192-d scalar and a 64-channel 3-D vector — updated jointly.",
            fontsize=11, color=MUTED, style="italic",
            ha="left", va="top", transform=ax.transAxes)

    # Incoming states (top of figure)
    _round_box(ax, 0.04, 0.78, 0.20, 0.08, fill="#f0f7f9", edge=ACCENT, lw=1.5)
    ax.text(0.14, 0.835, "scalar state  s_i", fontsize=12, fontweight="700",
            color=ACCENT, ha="center", va="center", transform=ax.transAxes)
    ax.text(0.14, 0.80, "192-d  ·  per atom", fontsize=10, color=MUTED,
            ha="center", va="center", transform=ax.transAxes)

    _round_box(ax, 0.30, 0.78, 0.20, 0.08, fill="#f0eef9", edge=PURPLE, lw=1.5)
    ax.text(0.40, 0.835, "vector state  v_i", fontsize=12, fontweight="700",
            color=PURPLE, ha="center", va="center", transform=ax.transAxes)
    ax.text(0.40, 0.80, "(3 × 64)  ·  per atom", fontsize=10, color=MUTED,
            ha="center", va="center", transform=ax.transAxes)

    _round_box(ax, 0.56, 0.78, 0.34, 0.08, fill="#fdf6ee", edge=WARN, lw=1.5)
    ax.text(0.73, 0.835, "edge features", fontsize=12, fontweight="700",
            color=WARN, ha="center", va="center", transform=ax.transAxes)
    ax.text(0.73, 0.80,
            "edge_attr (66-d RBF + dist + 1/dist)   ·   unit vector  r̂_ij",
            fontsize=10, color=MUTED,
            ha="center", va="center", transform=ax.transAxes)

    # Edge MLP
    _round_box(ax, 0.20, 0.59, 0.60, 0.12, fill=INK, edge="none")
    ax.text(0.50, 0.69, "Edge MLP",
            fontsize=13, fontweight="700", color="white",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, 0.635,
            "input: [ s_target  ‖  s_source  ‖  edge_attr ]      →      4 outputs",
            fontsize=10.5, color="white",
            ha="center", va="center", transform=ax.transAxes,
            family="DejaVu Sans Mono")

    # Arrows from inputs into edge MLP
    _arrow(ax, 0.14, 0.78, 0.30, 0.71, color=ACCENT)
    _arrow(ax, 0.40, 0.78, 0.42, 0.71, color=PURPLE)
    _arrow(ax, 0.73, 0.78, 0.65, 0.71, color=WARN)

    # Four edge-MLP outputs
    outputs = [
        ("scalar_message",  "192-d", 0.04, "#0b7285", "white"),
        ("scalar_gate",     "→ σ()   (192-d)", 0.275, "#5fb3c0", INK),
        ("vector_gate",     "→ σ()   (64-d)",  0.51,  "#a98bd1", INK),
        ("direction_scale", "(64-d)  →  ⊗ r̂_ij", 0.745, "#7048a8", "white"),
    ]
    for name, dim, x, fc, fg in outputs:
        _round_box(ax, x, 0.42, 0.21, 0.10, fill=fc, edge="none")
        ax.text(x + 0.105, 0.485, name,
                fontsize=11.5, fontweight="700", color=fg,
                ha="center", va="center", transform=ax.transAxes,
                family="DejaVu Sans Mono")
        ax.text(x + 0.105, 0.44, dim,
                fontsize=10, color=fg,
                ha="center", va="center", transform=ax.transAxes)
        _arrow(ax, x + 0.105, 0.59, x + 0.105, 0.52, color=NEUTRAL)

    # Combine into messages
    # Scalar message construction
    _round_box(ax, 0.04, 0.245, 0.44, 0.10, fill="#f0f7f9", edge=ACCENT, lw=1.5)
    ax.text(0.26, 0.31, "Scalar message",
            fontsize=12, fontweight="700", color=ACCENT,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.26, 0.27,
            "m_s = scalar_message ⊙ σ(scalar_gate)",
            fontsize=11, color=INK, family="DejaVu Sans Mono",
            ha="center", va="center", transform=ax.transAxes)

    # Vector message construction (THE EQUIVARIANT BIT)
    _round_box(ax, 0.52, 0.245, 0.44, 0.10, fill="#f0eef9", edge=PURPLE, lw=1.5)
    ax.text(0.74, 0.31, "Vector message  (← equivariant)",
            fontsize=12, fontweight="700", color=PURPLE,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.74, 0.27,
            "m_v = σ(vector_gate)·v_source  +  direction_scale ⊗ r̂_ij",
            fontsize=10.5, color=INK, family="DejaVu Sans Mono",
            ha="center", va="center", transform=ax.transAxes)

    # Aggregate + residual
    _round_box(ax, 0.04, 0.085, 0.92, 0.10, fill="#fff7e6", edge=WARN, lw=1.4)
    ax.text(0.50, 0.155, "Aggregate (mean over neighbours)  →  residual update  →  post-MLP from [ LN(s)  ‖  ‖v‖ ]",
            fontsize=12, fontweight="700", color=WARN,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, 0.115,
            "s ← s + Δs        v ← v + Δv        v ← v · (1 + 0.1·tanh(scale))",
            fontsize=11, color=INK, family="DejaVu Sans Mono",
            ha="center", va="center", transform=ax.transAxes)

    # Connect outputs to messages
    _arrow(ax, 0.145, 0.42, 0.20, 0.345, color=ACCENT_LIGHT)
    _arrow(ax, 0.38,  0.42, 0.30, 0.345, color=ACCENT_LIGHT)
    _arrow(ax, 0.615, 0.42, 0.66, 0.345, color="#a98bd1")
    _arrow(ax, 0.85,  0.42, 0.82, 0.345, color="#a98bd1")
    # v_source comes from the vector state input (long curve)
    ax.annotate("", xy=(0.62, 0.345), xytext=(0.40, 0.78),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>",
                                color=PURPLE, lw=1.2,
                                connectionstyle="arc3,rad=-0.3"))
    ax.text(0.495, 0.55, "v_source",
            fontsize=9, color=PURPLE, style="italic",
            ha="center", va="center", rotation=-12, transform=ax.transAxes)

    # Arrows from messages into aggregate
    _arrow(ax, 0.26, 0.245, 0.30, 0.185, color=ACCENT)
    _arrow(ax, 0.74, 0.245, 0.70, 0.185, color=PURPLE)

    # Footer note: equivariance explanation (full-width strip)
    _round_box(ax, 0.02, 0.005, 0.96, 0.06, fill="#f7fafc", edge=GRID, lw=1.0)
    ax.text(0.04, 0.034,
            "Why this is equivariant:",
            fontsize=11, fontweight="700", color=PURPLE,
            ha="left", va="center", transform=ax.transAxes)
    ax.text(0.21, 0.034,
            "both pieces of m_v are 3-D vectors that rotate with the structure "
            "(v_source is already a vector; r̂_ij × scalar is a vector). "
            "Scalar predictions later use ‖v‖, restoring rotation invariance.",
            fontsize=10, color=INK, style="italic",
            ha="left", va="center", transform=ax.transAxes)

    save(fig, "19_equivariant_layer.png")


# ---------------------------------------------------------------------------
# 20. Full model architecture (backbone → projections → heads)
# ---------------------------------------------------------------------------

def figure_full_architecture():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.98, "Full multitask architecture",
            fontsize=17, fontweight="bold", color=INK,
            ha="left", va="top", transform=ax.transAxes)
    ax.text(0.02, 0.94, "Shared equivariant backbone, three projection branches, learned uncertainty-weighted multitask loss.",
            fontsize=11, color=MUTED, style="italic",
            ha="left", va="top", transform=ax.transAxes)

    # Stage 1 — Inputs
    _round_box(ax, 0.02, 0.78, 0.18, 0.08, fill="#f7fafc", edge=GRID, lw=1.4)
    ax.text(0.11, 0.832, "Inputs", fontsize=12, fontweight="700", color=INK,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.11, 0.795,
            "z, 13 chem + 10 geom\nedges within 5 Å",
            fontsize=9.5, color=MUTED,
            ha="center", va="center", transform=ax.transAxes)

    # Stage 2 — Encoder
    _round_box(ax, 0.22, 0.78, 0.18, 0.08, fill=ACCENT_LIGHT, edge="none")
    ax.text(0.31, 0.832, "Encoder", fontsize=12, fontweight="700", color="white",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.31, 0.795,
            "embed(z) + MLP(features)\ns₀: 192-d    v₀ = 0",
            fontsize=9, color="white",
            ha="center", va="center", transform=ax.transAxes,
            family="DejaVu Sans Mono")

    # Stage 3 — Backbone stack
    _round_box(ax, 0.42, 0.78, 0.32, 0.08, fill=ACCENT, edge="none")
    ax.text(0.58, 0.832,
            "5 × Equivariant message-passing layers",
            fontsize=12, fontweight="700", color="white",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.58, 0.795,
            "joint scalar + vector state updates",
            fontsize=10, color="white",
            ha="center", va="center", transform=ax.transAxes)

    # Stage 4 — Output projection
    _round_box(ax, 0.76, 0.78, 0.22, 0.08, fill=INK, edge="none")
    ax.text(0.87, 0.832, "Output projection",
            fontsize=12, fontweight="700", color="white",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.87, 0.795,
            "MLP([s_final ‖ ‖v_final‖]) → 192-d",
            fontsize=9, color="white",
            ha="center", va="center", transform=ax.transAxes,
            family="DejaVu Sans Mono")

    # Arrows for stage 1→4
    for x1, x2 in [(0.20, 0.22), (0.40, 0.42), (0.74, 0.76)]:
        _arrow(ax, x1, 0.82, x2, 0.82, color=NEUTRAL, lw=2)

    # Three projection branches
    branches = [
        ("Structural\nbranch",   0.04, "#cbd5dc", "mean + max  (384-d)"),
        ("Magnetic\nbranch",     0.37, ACCENT_LIGHT, "MLP → mean + max + attention  (576-d)"),
        ("Ordering\nbranch",     0.70, "#a98bd1", "MLP → mean + max + attention  (576-d)"),
    ]
    for title, x, color, sub in branches:
        _round_box(ax, x, 0.58, 0.26, 0.12, fill=color, edge="none")
        ax.text(x + 0.13, 0.665, title, fontsize=12.5, fontweight="700",
                color="white",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + 0.13, 0.605, sub,
                fontsize=10, color="white",
                ha="center", va="center", transform=ax.transAxes,
                family="DejaVu Sans Mono")
        _arrow(ax, x + 0.13, 0.78, x + 0.13, 0.70, color=NEUTRAL, lw=2)

    # Site-moment-stats inductive bias band
    _round_box(ax, 0.04, 0.43, 0.92, 0.08, fill="#fff7e6", edge=WARN, lw=1.5)
    ax.text(0.50, 0.485,
            "Site-moment head  →  per-atom μ_i  →  8 statistics: signed mean, |mean|, abs mean, std, max|·|, +frac, −frac, cancellation",
            fontsize=11, fontweight="700", color=WARN,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, 0.445,
            "These 8 statistics are appended to every magnetic-prediction head — explicit FM/FiM/AFM signature.",
            fontsize=10, color=INK, style="italic",
            ha="center", va="center", transform=ax.transAxes)
    _arrow(ax, 0.50, 0.58, 0.50, 0.51, color=ACCENT_LIGHT, lw=2)

    # Seven heads at the bottom
    heads = [
        ("energy",                 "softplus",     "structural",             "#cbd5dc", INK),
        ("formation\nenergy",      "linear",       "structural",             "#cbd5dc", INK),
        ("band gap",               "softplus",     "structural",             "#cbd5dc", INK),
        ("is\nmagnetic",           "logit",        "magnetic + sitestats",   ACCENT_LIGHT, "white"),
        ("magnet-\nization",       "softplus(μ̄ + Δ)", "structural + mag + ss", ACCENT_LIGHT, "white"),
        ("site\nmoments",          "linear",       "magnetic per-atom",      ACCENT_LIGHT, "white"),
        ("ordering",               "4-way softmax","ord. + mag + ss + p_mag", "#a98bd1", "white"),
        ("T_c",                    "softplus",     "all three + ss",         WARN, "white"),
    ]
    n_heads = len(heads)
    head_gap = 0.012
    head_w = (1.0 - 2 * 0.02 - (n_heads - 1) * head_gap) / n_heads
    head_y = 0.18
    head_h = 0.17
    for i, (name, act, input_src, fc, fg) in enumerate(heads):
        x = 0.02 + i * (head_w + head_gap)
        _round_box(ax, x, head_y, head_w, head_h, fill=fc, edge="none")
        ax.text(x + head_w / 2, head_y + head_h * 0.75, name,
                fontsize=10.5, fontweight="700", color=fg,
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + head_w / 2, head_y + head_h * 0.42, act,
                fontsize=9, color=fg, family="DejaVu Sans Mono",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + head_w / 2, head_y + head_h * 0.18, input_src,
                fontsize=8, color=fg, style="italic",
                ha="center", va="center", transform=ax.transAxes)

    # Loss bar
    _round_box(ax, 0.02, 0.04, 0.96, 0.08, fill="#f0f7f9", edge=ACCENT, lw=1.5)
    ax.text(0.50, 0.095, "Masked multitask loss with learned task uncertainties",
            fontsize=12, fontweight="700", color=ACCENT,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.50, 0.055,
            "L = Σ_t   exp(−log σ²_t) · L_t · mask_t   +   log σ²_t        (each σ²_t is a learned per-task variance)",
            fontsize=10.5, color=INK, family="DejaVu Sans Mono",
            ha="center", va="center", transform=ax.transAxes)

    save(fig, "20_full_architecture.png")


# ---------------------------------------------------------------------------
# 21. "What's not vanilla" card
# ---------------------------------------------------------------------------

def figure_unusual_features():
    items = [
        ("Equivariant scalar / vector backbone",
         "Each atom carries a 192-d invariant scalar AND a 64-channel 3-D vector. "
         "Vector messages combine the source's existing vector with (edge unit vector × learned scalar) — "
         "so they rotate correctly with the structure. Invariance is restored by taking ‖v‖ before scalar predictions."),
        ("Joint scalar/vector update inside one layer",
         "A single layer outputs four things per edge — scalar_message, scalar_gate, vector_gate, direction_scale — "
         "and uses both gated scalar updates AND directional vector updates. Mean-aggregation + residual + post-MLP, "
         "with a tanh-bounded magnitude rescale on v to keep training stable."),
        ("Per-task node projections, not one shared head",
         "After the backbone, the node features get MLP-projected into THREE separate per-atom representations: "
         "structural, magnetic, ordering. Each branch then pools with its own strategy "
         "(mean+max for stability targets, mean+max+attention for ordering / magnetism)."),
        ("Site-moment statistics as a built-in inductive bias",
         "The site-moment head fires first and produces a per-atom μ_i. Eight crystal-level statistics are computed "
         "(signed mean, |mean|, abs mean, std, max|·|, positive fraction, negative fraction, cancellation) and "
         "appended to every downstream magnetic head — giving the network an explicit FM / FiM / AFM signature for free."),
        ("Magnetization = physical baseline + learned residual",
         "Total moment is predicted as softplus(|μ̄| + Δ) where |μ̄| is just the absolute mean of the predicted site "
         "moments. The model only has to learn a small correction, not the whole quantity."),
        ("Cascading ordering head",
         "The 4-class ordering head receives ordering_pool ⊕ magnetic_pool ⊕ site_stats ⊕ p_magnetic. "
         "The binary is-magnetic logit is concatenated INTO the ordering head's input, so the classifier is conditioned "
         "on whether the model already thinks the material is magnetic at all."),
        ("Physically constrained output activations",
         "energy, band_gap, magnetization and T_c all go through softplus — they can't predict negative values. "
         "formation energy stays linear (can be negative). ordering is a 4-way softmax."),
        ("Masked multitask loss with learned uncertainties",
         "Each prediction has a paired ground-truth mask. The loss for task t is exp(−log σ²_t) · L_t + log σ²_t, "
         "with σ²_t learned. This auto-balances tasks of very different scales — Tc (~100 K) vs E_hull (~0.05 eV) — "
         "without hand-tuned weights."),
    ]

    fig, ax = plt.subplots(figsize=(14, 11))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.985, "What's not vanilla about this GNN",
            fontsize=18, fontweight="bold", color=INK,
            ha="left", va="top", transform=ax.transAxes)
    ax.text(0.02, 0.948,
            "Backbone, message passing, head wiring, and training-loop choices that aren't the textbook recipe.",
            fontsize=11, color=MUTED, style="italic",
            ha="left", va="top", transform=ax.transAxes)

    n = len(items)
    top = 0.92
    bottom = 0.02
    row_h = (top - bottom) / n - 0.008
    accent_colors = [ACCENT, ACCENT, PURPLE, WARN, ACCENT, "#a98bd1", "#0b7285", "#7048a8"]

    for i, ((title, body), color) in enumerate(zip(items, accent_colors)):
        y = top - (i + 1) * (row_h + 0.008)
        _round_box(ax, 0.02, y, 0.96, row_h,
                   fill="#f7fafc", edge=GRID, lw=1.0)
        # Side accent bar
        ax.add_patch(plt.Rectangle((0.02, y), 0.005, row_h,
                                    facecolor=color, edgecolor="none",
                                    transform=ax.transAxes))
        # Number badge
        ax.text(0.038, y + row_h * 0.78, f"{i+1}",
                fontsize=12, fontweight="700", color="white",
                ha="center", va="center", transform=ax.transAxes,
                bbox=dict(facecolor=color, edgecolor="none",
                          boxstyle="circle,pad=0.30"))
        ax.text(0.07, y + row_h * 0.78, title,
                fontsize=12.5, fontweight="700", color=color,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(0.07, y + row_h * 0.32, body,
                fontsize=10.5, color=INK,
                ha="left", va="center", transform=ax.transAxes,
                wrap=True)

    save(fig, "21_unusual_features.png")


if __name__ == "__main__":
    figure_equivariant_layer()
    figure_full_architecture()
    figure_unusual_features()
