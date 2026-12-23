"""Generate slide-ready PNGs for the DFT / Quantum ESPRESSO section
and the Fe6Co2Ge headline result.

Sources:
  validation/fe6co2ge_mae_qe/RESULT.md
  validation/fe6co2ge_mae_qe/ft_scf_fm.in
  validation/fe6co2ge_mae_qe/ft_nscf_001_long.in
  scripts/cluster/qe_pw.slurm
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
# 13. DFT pipeline schematic
# ---------------------------------------------------------------------------

def figure_dft_pipeline():
    """Five-stage DFT validation flow: SCF FM → check NM/FiM → force-theorem MAE."""
    stages = [
        ("GNN shortlist",        "candidate from\nGNoME screen",                 "#cbd5dc", INK),
        ("Scalar SCF",           "collinear FM\nPBEsol, USPP",                   ACCENT_LIGHT, "white"),
        ("Compare\nNM / FiM / FM","is the magnetic\nstate the lowest?",          ACCENT, "white"),
        ("Noncollinear NSCF",    "fully relativistic\n[001] and [100] dirs.",   ACCENT, "white"),
        ("Force-theorem\nMAE",   "ΔE = E[100] − E[001]\n→ easy axis & K₁",      WARN, "white"),
    ]
    n = len(stages)
    fig, ax = plt.subplots(figsize=(15, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w = 0.165
    gap = (1.0 - n * box_w) / (n + 1)
    y = 0.30
    h = 0.50

    for i, (title, sub, fill, fg) in enumerate(stages):
        x = gap + i * (box_w + gap)
        box = FancyBboxPatch((x, y), box_w, h,
                             boxstyle="round,pad=0.005,rounding_size=0.020",
                             facecolor=fill, edgecolor="none",
                             transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + h * 0.72, title,
                fontsize=12.5, fontweight="700", color=fg,
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + box_w / 2, y + h * 0.32, sub,
                fontsize=10, color=fg,
                ha="center", va="center", transform=ax.transAxes)
        # Stage number badge
        ax.text(x + 0.012, y + h - 0.06, f"{i+1}",
                fontsize=10, fontweight="700", color=fill if fg == "white" else "white",
                ha="left", va="top", transform=ax.transAxes,
                bbox=dict(facecolor=fg, edgecolor="none",
                          boxstyle="circle,pad=0.25"))
        if i < n - 1:
            arrow = FancyArrowPatch(
                (x + box_w + 0.003, y + h / 2),
                (x + box_w + gap - 0.003, y + h / 2),
                arrowstyle="-|>", mutation_scale=14,
                color=NEUTRAL, lw=1.6, transform=ax.transAxes)
            ax.add_patch(arrow)

    ax.text(0.5, 0.92, "Quantum ESPRESSO 7.4.1 validation pipeline",
            fontsize=16, fontweight="bold", color=INK,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.5, 0.10,
            "Stages 2–3 are quick smoke tests (does DFT agree with the model's magnetic call?). "
            "Stages 4–5 are the expensive anisotropy calculation.",
            fontsize=10.5, color=MUTED, ha="center", va="center",
            style="italic", transform=ax.transAxes)
    save(fig, "13_dft_pipeline.png")


# ---------------------------------------------------------------------------
# 14. QE / cluster setup card
# ---------------------------------------------------------------------------

def figure_qe_setup():
    """Two-column spec card: numerical setup + cluster setup."""
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.0, 1.0, "DFT setup",
            fontsize=16, fontweight="bold", color=INK,
            ha="left", va="top", transform=ax.transAxes)

    # Left column — physics setup
    left_x = 0.02
    right_x = 0.52
    col_w = 0.46

    ax.add_patch(plt.Rectangle((left_x, 0.04), col_w, 0.88,
                                facecolor="#f7fafc", edgecolor=GRID,
                                linewidth=1.2, transform=ax.transAxes))
    ax.text(left_x + 0.02, 0.85, "Numerics",
            fontsize=12, fontweight="700", color=ACCENT,
            ha="left", va="center", transform=ax.transAxes,
            bbox=dict(facecolor="white", edgecolor=ACCENT,
                      boxstyle="round,pad=0.3", linewidth=1.2))

    physics = [
        ("Code",                "QE 7.4.1"),
        ("XC functional",       "PBEsol (GGA)"),
        ("Pseudopotentials",    "USPP · PSlibrary"),
        ("Wavefunction cutoff", "75 Ry"),
        ("Density cutoff",      "600 Ry"),
        ("Smearing",            "MV · 0.02 Ry"),
        ("SCF convergence",     "1e-8 Ry"),
        ("k-points (SCF)",      "6 × 6 × 4"),
        ("k-points (NSCF)",     "10 × 10 × 6"),
        ("SOC",                 "noncollinear · spin-orbit"),
    ]
    for i, (k, v) in enumerate(physics):
        y = 0.75 - i * 0.064
        ax.text(left_x + 0.03, y, k,
                fontsize=11, color=MUTED,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(left_x + col_w - 0.02, y, v,
                fontsize=11.5, fontweight="600", color=INK,
                ha="right", va="center", transform=ax.transAxes,
                family="DejaVu Sans Mono")

    # Right column — cluster setup
    ax.add_patch(plt.Rectangle((right_x, 0.04), col_w, 0.88,
                                facecolor="#fdf6ee", edgecolor=GRID,
                                linewidth=1.2, transform=ax.transAxes))
    ax.text(right_x + 0.02, 0.85, "Cluster execution (LUNARC, Lund)",
            fontsize=12, fontweight="700", color=WARN,
            ha="left", va="center", transform=ax.transAxes,
            bbox=dict(facecolor="white", edgecolor=WARN,
                      boxstyle="round,pad=0.3", linewidth=1.2))

    cluster = [
        ("Scheduler",       "Slurm"),
        ("Partition",       "lu48"),
        ("MPI ranks",       "16 · 1 node"),
        ("Memory",          "24 GB"),
        ("Wall-clock cap",  "4 h · resumable"),
        ("Module stack",    "GCC 12.3 · OMPI 4.1.5"),
        ("Scratch",         "local /tmp · rsync 300 s"),
        ("Restart",         "disk_io=high · wfc"),
        ("Sync target",     "validation/<case>/tmp/"),
        ("Output capture",  "tee → <input>.out"),
    ]
    for i, (k, v) in enumerate(cluster):
        y = 0.75 - i * 0.064
        ax.text(right_x + 0.03, y, k,
                fontsize=11, color=MUTED,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(right_x + col_w - 0.02, y, v,
                fontsize=11.5, fontweight="600", color=INK,
                ha="right", va="center", transform=ax.transAxes,
                family="DejaVu Sans Mono")
    save(fig, "14_qe_setup.png")


# ---------------------------------------------------------------------------
# 15. Fe6Co2Ge structure card
# ---------------------------------------------------------------------------

def figure_structure_card():
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.add_patch(plt.Rectangle((0.0, 0.86), 1.0, 0.14,
                                facecolor=INK, edgecolor="none",
                                transform=ax.transAxes))
    ax.text(0.03, 0.935, "Fe₆Co₂Ge",
            fontsize=30, fontweight="bold", color="white",
            ha="left", va="center", transform=ax.transAxes)
    ax.text(0.03, 0.89, "GNoME id  9d7cf9b43f  ·  trigonal P3m1  ·  9 atoms / unit cell",
            fontsize=11.5, color="#cbd5dc",
            ha="left", va="center", transform=ax.transAxes)

    # Composition pie (visual count of atoms)
    inset = fig.add_axes([0.72, 0.20, 0.24, 0.60])
    sizes = [6, 2, 1]
    labels = ["Fe ×6", "Co ×2", "Ge ×1"]
    colors = ["#c9462c", "#0b7285", "#52606d"]
    wedges, _ = inset.pie(sizes, colors=colors, startangle=90,
                          wedgeprops=dict(width=0.34, edgecolor="white", linewidth=2))
    inset.text(0, 0.05, "9 atoms",
               ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
    inset.text(0, -0.15, "per unit cell",
               ha="center", va="center", fontsize=10, color=MUTED)
    inset.legend(wedges, labels, loc="lower center",
                 bbox_to_anchor=(0.5, -0.18), frameon=False,
                 fontsize=11, ncol=3, handletextpad=0.5)
    inset.set_aspect("equal")

    # Left specs
    specs_left = [
        ("Space group",      "P3m1 (no. 156)"),
        ("Crystal system",   "trigonal"),
        ("Lattice a",        "4.0267 Å"),
        ("Lattice c",        "7.4613 Å"),
        ("Cell volume",      "104.77 Å³"),
        ("Density",          "~7.8 g/cm³ (estimate)"),
    ]
    for i, (k, v) in enumerate(specs_left):
        y = 0.74 - i * 0.085
        ax.text(0.03, y, k,
                fontsize=11.5, color=MUTED,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(0.38, y, v,
                fontsize=14, fontweight="bold", color=INK,
                ha="right", va="center", transform=ax.transAxes,
                family="DejaVu Sans Mono")

    # Why-it's-interesting pill list (narrower so the donut has room)
    bullets = [
        ("Rare-earth-free",         OK),
        ("Strong FM (p ≈ 1.0)",     ACCENT),
        ("T_c ≈ 459 K · room temp", ACCENT),
        ("Low cost: Fe·Co·Ge",      OK),
    ]
    ax.text(0.43, 0.80, "Why we picked it",
            fontsize=11, fontweight="700", color=MUTED,
            ha="left", va="center", transform=ax.transAxes)
    for i, (txt, color) in enumerate(bullets):
        y = 0.70 - i * 0.085
        ax.text(0.43, y, "● " + txt,
                fontsize=12, color=color, fontweight="600",
                ha="left", va="center", transform=ax.transAxes)
    save(fig, "15_fe6co2ge_structure.png")


# ---------------------------------------------------------------------------
# 16. End-to-end Fe6Co2Ge journey
# ---------------------------------------------------------------------------

def figure_fe6co2ge_journey():
    stages = [
        ("GNoME library",      "381k stable\nstructures",                          NEUTRAL),
        ("GNN screen",         "FM @ 99.997%\nM = 1.98 μB/atom\nT_c = 459 K",      ACCENT_LIGHT),
        ("DFT (SCF)",          "FM is ground state\nNM is 423 meV worse",          ACCENT),
        ("DFT (SOC, NSCF)",    "noncollinear bands\nfor [100] & [001]",            ACCENT),
        ("Force-theorem MAE",  "+15.93 MJ/m³\neasy axis [001]",                    WARN),
    ]
    n = len(stages)
    fig, ax = plt.subplots(figsize=(15.5, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w = 0.165
    gap = (1.0 - n * box_w) / (n + 1)
    y = 0.18
    h = 0.62

    for i, (title, sub, color) in enumerate(stages):
        x = gap + i * (box_w + gap)
        box = FancyBboxPatch((x, y), box_w, h,
                             boxstyle="round,pad=0.005,rounding_size=0.020",
                             facecolor=color, edgecolor="none",
                             transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + h * 0.78, title,
                fontsize=12, fontweight="700", color="white",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(x + box_w / 2, y + h * 0.40, sub,
                fontsize=10.5, color="white",
                ha="center", va="center", transform=ax.transAxes)
        if i < n - 1:
            arrow = FancyArrowPatch(
                (x + box_w + 0.003, y + h / 2),
                (x + box_w + gap - 0.003, y + h / 2),
                arrowstyle="-|>", mutation_scale=16,
                color=NEUTRAL, lw=1.8, transform=ax.transAxes)
            ax.add_patch(arrow)

    ax.text(0.5, 0.92, "Fe₆Co₂Ge — full pipeline trace",
            fontsize=16, fontweight="bold", color=INK,
            ha="center", va="center", transform=ax.transAxes)
    ax.text(0.5, 0.06,
            "From a 381k-structure haystack to one shortlisted candidate with a measured anisotropy.",
            fontsize=10.5, color=MUTED, style="italic",
            ha="center", va="center", transform=ax.transAxes)
    save(fig, "16_fe6co2ge_journey.png")


# ---------------------------------------------------------------------------
# 17. MAE result (the headline number)
# ---------------------------------------------------------------------------

def figure_mae_result():
    """The headline: E[100] - E[001] = +10.41 meV/cell = +15.93 MJ/m^3, easy axis [001]."""
    fig = plt.figure(figsize=(13.5, 6.6))

    # Left panel: the [100] vs [001] band-energy comparison
    ax_left = fig.add_axes([0.06, 0.12, 0.40, 0.74])
    states = ["[100]", "[001]"]
    e_100 = -1877.5428032682614
    e_001 = -1877.5532175695848
    energies = [e_100, e_001]
    # Plot as differences from the lower one, in meV.
    ref = min(energies)
    deltas = [(e - ref) * 1000.0 for e in energies]
    colors = ["#cbd5dc", WARN]
    bars = ax_left.bar(states, deltas, color=colors, width=0.45,
                       edgecolor="none")
    for bar, v, raw in zip(bars, deltas, energies):
        ax_left.text(bar.get_x() + bar.get_width() / 2, v + 0.7,
                     f"{v:.2f} meV",
                     ha="center", va="bottom",
                     fontsize=13, fontweight="bold", color=INK)
        ax_left.text(bar.get_x() + bar.get_width() / 2, -1.2,
                     f"{raw:.4f} eV",
                     ha="center", va="top",
                     fontsize=9.5, color=MUTED, family="DejaVu Sans Mono")

    ax_left.set_ylim(-2.2, 14)
    ax_left.set_ylabel("Band energy above [001]   (meV / cell)", fontsize=11)
    ax_left.yaxis.grid(True, color=GRID, lw=1)
    ax_left.set_axisbelow(True)
    ax_left.spines["left"].set_color(GRID)
    ax_left.spines["bottom"].set_color(GRID)
    ax_left.tick_params(axis="x", labelsize=13)
    ax_left.set_title("SOC band-energy comparison",
                      fontsize=13, fontweight="bold", loc="left", pad=10)

    # Annotate the gap with an arrow
    ax_left.annotate("", xy=(1, deltas[0]), xytext=(1, 0),
                     arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
    ax_left.text(1.18, deltas[0] / 2, "Δ = 10.41 meV/cell",
                 fontsize=11.5, fontweight="700", color=INK,
                 ha="left", va="center")

    # Right panel: the headline values
    ax_right = fig.add_axes([0.52, 0.10, 0.45, 0.78])
    ax_right.set_xlim(0, 1)
    ax_right.set_ylim(0, 1)
    ax_right.axis("off")

    # Easy-axis verdict
    ax_right.add_patch(plt.Rectangle((0.0, 0.78), 1.0, 0.20,
                                     facecolor=OK, edgecolor="none",
                                     transform=ax_right.transAxes))
    ax_right.text(0.5, 0.93, "Easy axis along [001]",
                  fontsize=18, fontweight="bold", color="white",
                  ha="center", va="center", transform=ax_right.transAxes)
    ax_right.text(0.5, 0.83, "favorable sign — uniaxial anisotropy candidate",
                  fontsize=11, color="white",
                  ha="center", va="center", transform=ax_right.transAxes)

    # Big number
    ax_right.text(0.5, 0.58, "+15.93 MJ/m³",
                  fontsize=44, fontweight="bold", color=WARN,
                  ha="center", va="center", transform=ax_right.transAxes)
    ax_right.text(0.5, 0.45, "first-pass magnetocrystalline anisotropy energy",
                  fontsize=11.5, color=MUTED, style="italic",
                  ha="center", va="center", transform=ax_right.transAxes)

    # Sub-values row
    sub = [
        ("Per cell",   "+10.41 meV"),
        ("Per atom",   "+1.16 meV"),
        ("Conversion", "1 meV/cell\n≈ 1.529 MJ/m³"),
    ]
    n_sub = len(sub)
    sub_gap = 0.018
    sub_w = (1.0 - 2 * 0.02 - (n_sub - 1) * sub_gap) / n_sub
    sub_h = 0.20
    sub_y = 0.16
    for i, (k, v) in enumerate(sub):
        x = 0.02 + i * (sub_w + sub_gap)
        ax_right.add_patch(plt.Rectangle((x, sub_y), sub_w, sub_h,
                                         facecolor="#f7fafc", edgecolor=GRID,
                                         linewidth=1.0,
                                         transform=ax_right.transAxes))
        ax_right.text(x + sub_w / 2, sub_y + sub_h * 0.62, v,
                      fontsize=12, fontweight="bold", color=INK,
                      ha="center", va="center", transform=ax_right.transAxes,
                      family="DejaVu Sans Mono")
        ax_right.text(x + sub_w / 2, sub_y + sub_h * 0.18, k,
                      fontsize=10, color=MUTED,
                      ha="center", va="center", transform=ax_right.transAxes)

    ax_right.text(0.5, 0.08,
                  "First-pass force-theorem on ideal crystal — pending tighter convergence study.",
                  fontsize=9.5, color=MUTED, style="italic",
                  ha="center", va="center", transform=ax_right.transAxes)

    fig.suptitle("Fe₆Co₂Ge magnetocrystalline anisotropy (force-theorem)",
                 fontsize=16, fontweight="bold", y=0.97)
    save(fig, "17_mae_result.png")


# ---------------------------------------------------------------------------
# 18. MAE in context — bar chart against well-known permanent magnets
# ---------------------------------------------------------------------------

def figure_mae_context():
    """Anisotropy K1 of well-known permanent magnets vs Fe6Co2Ge first-pass.

    Reference values are textbook order-of-magnitude (J/m^3):
      Nd2Fe14B   ~  4.9  MJ/m^3
      SmCo5      ~ 17.0  MJ/m^3
      Sm2Co17    ~  3.3  MJ/m^3
      BaFe12O19  ~  0.45 MJ/m^3 (hard ferrite)
      AlNiCo 5   ~  0.10 MJ/m^3
      L1_0 FeNi  ~  1.0  MJ/m^3
      Fe (bcc)   ~  0.05 MJ/m^3
    """
    materials = [
        ("Fe (bcc)",       0.05,  "rare-earth-free", NEUTRAL,    False),
        ("AlNiCo 5",       0.10,  "rare-earth-free", NEUTRAL,    False),
        ("BaFe₁₂O₁₉",     0.45,  "rare-earth-free", NEUTRAL,    False),
        ("L1₀-FeNi",      1.00,  "rare-earth-free", NEUTRAL,    False),
        ("Sm₂Co₁₇",      3.3,   "rare-earth",      ACCENT_LIGHT, False),
        ("Nd₂Fe₁₄B",     4.9,   "rare-earth",      ACCENT_LIGHT, False),
        ("SmCo₅",         17.0,  "rare-earth",      ACCENT_LIGHT, False),
        ("Fe₆Co₂Ge*",     15.93, "this work",       WARN,         True),
    ]
    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    names = [m[0] for m in materials]
    vals = [m[1] for m in materials]
    colors = [m[3] for m in materials]
    is_this = [m[4] for m in materials]

    y = np.arange(len(materials))
    bars = ax.barh(y, vals, color=colors, edgecolor="none", height=0.66)

    for bar, v, this in zip(bars, vals, is_this):
        ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}" if v < 1 else f"{v:.1f}",
                ha="left", va="center",
                fontsize=11.5, fontweight="700" if this else "600",
                color=WARN if this else INK)

    # Highlight the this-work row
    for i, this in enumerate(is_this):
        if this:
            ax.axhspan(i - 0.4, i + 0.4, color="#fdf6ee", zorder=0)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 22)
    ax.set_xlabel("Magnetocrystalline anisotropy K₁   (MJ / m³)",
                  fontsize=11)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Where Fe₆Co₂Ge lands among known permanent magnets",
                 fontsize=15, fontweight="bold", loc="left", pad=14)

    # Legend by row category — placed above the chart so it never collides with bars.
    cats = [
        ("rare-earth-free (reference)",     NEUTRAL),
        ("rare-earth (state-of-the-art)",   ACCENT_LIGHT),
        ("this work, first-pass",           WARN),
    ]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats]
    ax.legend(handles, [c[0] for c in cats],
              loc="lower center", bbox_to_anchor=(0.5, -0.30),
              frameon=False, fontsize=10.5, ncol=3)

    ax.text(0.0, -0.40,
            "* Fe₆Co₂Ge value is a first-pass force-theorem result on the ideal GNoME crystal "
            "(no relaxation, no SOC convergence study).  Reference values are textbook K₁.",
            fontsize=9, color=MUTED, style="italic", transform=ax.transAxes)
    save(fig, "18_mae_context.png")


if __name__ == "__main__":
    figure_dft_pipeline()
    figure_qe_setup()
    figure_structure_card()
    figure_fe6co2ge_journey()
    figure_mae_result()
    figure_mae_context()
