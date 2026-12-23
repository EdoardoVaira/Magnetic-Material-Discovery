"""Generate slide-ready PNGs for the GNoME screening + DFT validation section.

Source numbers:
  runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/summary.json
  runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/top30_low_cost.csv
  validation/qe_smoke/RESULT.md
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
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

ORDERING_COLORS = {
    "NM":  "#8c9aa6",
    "FM":  "#0b7285",
    "FiM": "#5fb3c0",
    "AFM": "#c9462c",
}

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
# 6. Screening funnel
# ---------------------------------------------------------------------------

def figure_funnel():
    stages = [
        ("GNoME structures screened",          406_873, ACCENT,       ""),
        ("Predicted magnetic (FM or FiM)",     150_041, ACCENT,       "of 406,873"),
        ("Rare-earth-free magnetic",            50_832, ACCENT_LIGHT, "filter on chemistry"),
        ("Room-temperature-magnet-like",         1_279, "#7fc8d1",    "T_c high & moment large"),
        ("DFT-validated shortlist",                  3, WARN,         "Fe₂Co · VFe₁₅ · Fe₆Co₂Ge"),
    ]

    fig, ax = plt.subplots(figsize=(11, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    n = len(stages)
    top = 0.95
    bottom = 0.08
    band_h = (top - bottom) / n - 0.012
    max_count = stages[0][1]

    for i, (label, count, color, sub) in enumerate(stages):
        # Width proportional to log so tiny final stages stay visible.
        w = 0.15 + 0.78 * (np.log10(count + 1) / np.log10(max_count + 1))
        x = (1.0 - w) / 2
        y = top - (i + 1) * (band_h + 0.012)
        box = FancyBboxPatch((x, y), w, band_h,
                             boxstyle="round,pad=0.002,rounding_size=0.012",
                             facecolor=color, edgecolor="none",
                             transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(0.5, y + band_h * 0.62, f"{count:,}",
                fontsize=22, fontweight="bold", color="white",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(0.5, y + band_h * 0.28, label,
                fontsize=11.5, color="white", fontweight="600",
                ha="center", va="center", transform=ax.transAxes)
        if sub:
            ax.text(x + w + 0.012, y + band_h / 2, sub,
                    fontsize=9.5, color=MUTED, style="italic",
                    ha="left", va="center", transform=ax.transAxes)
        # Down-arrow between bands.
        if i < n - 1:
            ax.annotate("",
                        xy=(0.5, y - 0.006),
                        xytext=(0.5, y - 0.006 + 0.011),
                        xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color=NEUTRAL, lw=1.2))

    ax.text(0.5, 0.99, "GNoME screening funnel",
            fontsize=15, fontweight="bold", color=INK,
            ha="center", va="top", transform=ax.transAxes)
    save(fig, "06_screening_funnel.png")


# ---------------------------------------------------------------------------
# 7. Predicted ordering split (donut)
# ---------------------------------------------------------------------------

def figure_ordering_donut():
    counts = {
        "NM": 250_338,
        "FM":  94_611,
        "FiM": 55_430,
        "AFM":  6_494,
    }
    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    total = sum(values)
    colors = [ORDERING_COLORS[k] for k in labels]

    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    wedges, _ = ax.pie(values, colors=colors, startangle=90,
                       wedgeprops=dict(width=0.32, edgecolor="white", linewidth=2))
    ax.text(0, 0.08, f"{total:,}",
            ha="center", va="center", fontsize=22, fontweight="bold", color=INK)
    ax.text(0, -0.12, "structures screened",
            ha="center", va="center", fontsize=11, color=MUTED)

    # Legend with counts and percentages.
    legend_lines = [
        f"{lbl}   {counts[lbl]:>8,}   ({counts[lbl] / total * 100:5.1f}%)"
        for lbl in labels
    ]
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORDERING_COLORS[lbl]) for lbl in labels]
    ax.legend(handles, legend_lines, loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=11,
              handlelength=1.2, handletextpad=0.8,
              prop={"family": "DejaVu Sans Mono"})

    ax.set_title("Predicted magnetic ordering across GNoME",
                 fontsize=15, fontweight="bold", pad=10, loc="left")
    save(fig, "07_ordering_donut.png")


# ---------------------------------------------------------------------------
# 8. Top 5 shortlist card
# ---------------------------------------------------------------------------

def figure_top5_table():
    rows = [
        # rank, formula, structure, ordering, moment μB/atom, Tc K, E_hull eV/atom, status
        (1, "VFe₁₅",        "cubic, Pm-3m",     "FiM", 2.29, 466, 0.018, "DFT ✔  FM ≈ FiM (local-moment FiM)"),
        (2, "Fe₂Co",         "trigonal, P-3m1",  "FM",  2.56, 433, 0.026, "DFT ✔  FM confirmed"),
        (3, "Fe₆Co₂Ge",      "trigonal, P3m1",   "FM",  1.98, 459, 0.022, "DFT ✔  FM confirmed → MAE follow-up"),
        (4, "TiMn₃Co₄",      "trigonal, R-3m",   "FiM", 1.81, 353, 0.009, "not yet validated"),
        (5, "Mn₂GaCo₄Si",    "trigonal, R-3m",   "FM",  1.33, 434, 0.010, "not yet validated"),
    ]
    headers = ["#", "Formula", "Crystal", "Pred.\nordering",
               "Moment\n(μB/atom)", "T_c\n(K)", "E_hull\n(eV/atom)", "Status"]
    col_widths = [0.035, 0.115, 0.155, 0.105, 0.095, 0.07, 0.10, 0.325]
    assert abs(sum(col_widths) - 1.0) < 1e-9

    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0, 1.04, "Top 5 rare-earth-free shortlist (low-cost ranking)",
            fontsize=15, fontweight="bold", color=INK, transform=ax.transAxes)

    # Column x-edges (cumulative)
    edges = [0.0]
    for w in col_widths:
        edges.append(edges[-1] + w)

    # Header row
    header_y = 0.85
    for j, h in enumerate(headers):
        if j == 7:
            ax.text(edges[j] + 0.012, header_y, h,
                    ha="left", va="center", fontsize=10.5, fontweight="700",
                    color=MUTED, transform=ax.transAxes)
        else:
            ax.text(edges[j] + col_widths[j] / 2, header_y, h,
                    ha="center", va="center", fontsize=10.5, fontweight="700",
                    color=MUTED, transform=ax.transAxes)
    # Header underline
    ax.plot([0.005, 0.995], [0.76, 0.76],
            color=INK, lw=1.2, transform=ax.transAxes)

    # Body rows
    row_h = 0.13
    for i, row in enumerate(rows):
        y_center = 0.68 - i * row_h
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0.003, y_center - row_h / 2 + 0.005),
                                       0.994, row_h - 0.01,
                                       facecolor="#f7fafc", edgecolor="none",
                                       transform=ax.transAxes))
        cells = [str(row[0]), row[1], row[2], row[3],
                 f"{row[4]:.2f}", f"{row[5]:.0f}", f"{row[6]:.3f}", row[7]]
        for j, cell in enumerate(cells):
            weight = "700" if j in (1, 3) else "normal"
            color = INK
            if j == 3:
                color = ORDERING_COLORS.get(row[3], INK)
            if j == 7:
                color = OK if cell.startswith("DFT") else MUTED
                ax.text(edges[j] + 0.012, y_center, cell,
                        ha="left", va="center", fontsize=11,
                        fontweight=weight, color=color, transform=ax.transAxes)
            else:
                ax.text(edges[j] + col_widths[j] / 2, y_center, cell,
                        ha="center", va="center", fontsize=11,
                        fontweight=weight, color=color, transform=ax.transAxes)
    save(fig, "08_top5_table.png")


# ---------------------------------------------------------------------------
# 9. Model vs DFT — magnetic ground state ΔE diagram
# ---------------------------------------------------------------------------

def figure_dft_ordering_energies():
    # ΔE = E(state) - E(FM), in meV/atom. FM is the zero line for each.
    candidates = [
        ("Fe₂Co",      {"FM": 0.0,  "FiM": 240.90,  "NM": 558.10}, "Predicted FM ✔"),
        ("VFe₁₅",      {"FM": 0.0,  "FiM": 0.0035,  "NM": 386.94}, "Predicted FiM → FM≈FiM"),
        ("Fe₆Co₂Ge",   {"FM": 0.0,  "FiM": 244.72,  "NM": 422.94}, "Predicted FM ✔"),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.4))

    states = ["FM", "FiM", "NM"]
    colors = [ORDERING_COLORS[s] for s in states]
    n_cand = len(candidates)
    group_w = 0.78
    bar_w = group_w / len(states)
    x_centers = np.arange(n_cand)

    for s_idx, state in enumerate(states):
        vals = [c[1][state] for c in candidates]
        positions = x_centers + (s_idx - 1) * bar_w
        bars = ax.bar(positions, vals, width=bar_w * 0.92,
                      color=colors[s_idx], edgecolor="none", label=state)
        for cand_idx, (bar, v) in enumerate(zip(bars, vals)):
            if state == "FM":
                # The FM=0 baseline is implicit; only annotate when degeneracy matters.
                continue
            if v < 1.0:
                txt = f"{v:.3g}"
                # Push the tiny VFe15 FiM label up so it doesn't collide.
                y_off = 35
            else:
                txt = f"{v:.1f}"
                y_off = 12
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_off,
                    txt, ha="center", va="bottom",
                    fontsize=10, fontweight="600", color=INK)

    ax.axhline(0, color=INK, lw=1.0)
    ax.set_xticks(x_centers)
    ax.set_xticklabels([f"{c[0]}\n{c[2]}" for c in candidates], fontsize=11)
    ax.set_ylabel("ΔE relative to FM  (meV / atom)", fontsize=11)
    ax.set_ylim(-30, 650)
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="upper right", frameon=False, ncol=3, fontsize=11)
    ax.set_title("DFT magnetic ground state — energy above FM",
                 fontsize=15, fontweight="bold", loc="left", pad=14)
    ax.text(0, -0.18,
            "Bars above zero mean that ordering is energetically worse than FM. "
            "NM is far above FM in all three cases — strong magnetism confirmed.",
            fontsize=9.5, color=MUTED, style="italic", transform=ax.transAxes)
    save(fig, "09_dft_energies.png")


# ---------------------------------------------------------------------------
# 10. Predicted vs DFT moment per atom
# ---------------------------------------------------------------------------

def figure_moment_pred_vs_dft():
    rows = [
        ("Fe₂Co",     2.561, 2.335),
        ("VFe₁₅",     2.287, 1.930),
        ("Fe₆Co₂Ge",  1.984, 1.920),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.2))

    x = np.arange(len(rows))
    w = 0.36
    pred = [r[1] for r in rows]
    dft  = [r[2] for r in rows]

    bars_p = ax.bar(x - w / 2, pred, width=w, color=ACCENT_LIGHT,
                    edgecolor="none", label="Model predicted")
    bars_d = ax.bar(x + w / 2, dft,  width=w, color=ACCENT,
                    edgecolor="none", label="DFT (QE 7.4.1)")

    for bars, vals in [(bars_p, pred), (bars_d, dft)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04,
                    f"{v:.2f}",
                    ha="center", va="bottom",
                    fontsize=10.5, fontweight="600", color=INK)

    # Annotate the absolute error per candidate
    for i, (label, p, d) in enumerate(rows):
        err = abs(p - d)
        ax.text(i, max(p, d) + 0.42,
                f"|Δ| = {err:.2f} μB",
                ha="center", va="bottom", fontsize=10, color=MUTED, style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=12, fontweight="600")
    ax.set_ylabel("Moment per atom  (μB)", fontsize=11)
    ax.set_ylim(0, 3.4)
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(GRID)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=11)
    ax.set_title("Moment per atom — model vs DFT",
                 fontsize=15, fontweight="bold", loc="left", pad=14)
    save(fig, "10_moment_pred_vs_dft.png")


# ---------------------------------------------------------------------------
# 11. Per-candidate ordering probabilities (stacked horizontal)
# ---------------------------------------------------------------------------

def figure_ordering_probs():
    rows = [
        ("VFe₁₅",        {"NM": 0.0000, "FM": 0.0045, "FiM": 0.9955, "AFM": 0.0000}),
        ("Fe₂Co",        {"NM": 0.0000, "FM": 0.9976, "FiM": 0.0024, "AFM": 0.0000}),
        ("Fe₆Co₂Ge",     {"NM": 0.0000, "FM": 1.0000, "FiM": 0.0000, "AFM": 0.0000}),
        ("TiMn₃Co₄",     {"NM": 0.0000, "FM": 0.0142, "FiM": 0.9857, "AFM": 0.0000}),
        ("Mn₂GaCo₄Si",   {"NM": 0.0000, "FM": 0.9996, "FiM": 0.0004, "AFM": 0.0000}),
    ]
    classes = ["NM", "FM", "FiM", "AFM"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    y = np.arange(len(rows))[::-1]
    bottoms = np.zeros(len(rows))
    for c in classes:
        vals = np.array([r[1][c] for r in rows])
        ax.barh(y, vals, left=bottoms, height=0.58,
                color=ORDERING_COLORS[c], edgecolor="white", linewidth=1.0,
                label=c)
        for yi, v, b in zip(y, vals, bottoms):
            if v > 0.05:
                ax.text(b + v / 2, yi, f"{v*100:.1f}%",
                        ha="center", va="center", fontsize=10,
                        fontweight="700", color="white")
        bottoms += vals

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5, fontweight="600")
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", frameon=False, ncol=4, fontsize=10.5,
              bbox_to_anchor=(0.5, -0.28))
    ax.set_title("Predicted ordering probabilities — shortlist",
                 fontsize=15, fontweight="bold", loc="left", pad=14)
    save(fig, "11_shortlist_probs.png")


# ---------------------------------------------------------------------------
# 12. Predicted vs DFT spec sheets (the side-by-side cards)
# ---------------------------------------------------------------------------

def figure_pred_vs_dft_cards():
    candidates = [
        {
            "formula": "Fe₂Co",
            "header": "trigonal · P-3m1 · 6 atoms",
            "model": [
                ("Ordering",   "FM",        "99.8% confidence"),
                ("Moment",     "2.56",      "μB / atom"),
                ("T_c",        "433",       "K"),
                ("E_hull",     "0.026",     "eV / atom"),
            ],
            "dft": [
                ("Ground state",  "FM",       "FM < FiM < NM"),
                ("ΔE(FiM − FM)", "+240.9",    "meV / atom"),
                ("ΔE(NM − FM)",  "+558.1",    "meV / atom"),
                ("Moment",        "2.33",     "μB / atom"),
            ],
            "verdict": ("FM confirmed", OK),
        },
        {
            "formula": "VFe₁₅",
            "header": "cubic · Pm-3m · 16 atoms",
            "model": [
                ("Ordering",   "FiM",       "99.5% confidence"),
                ("Moment",     "2.29",      "μB / atom"),
                ("T_c",        "466",       "K"),
                ("E_hull",     "0.018",     "eV / atom"),
            ],
            "dft": [
                ("Ground state",  "FM ≈ FiM", "tied within DFT noise"),
                ("ΔE(FM − FiM)", "−0.0035",   "meV / atom  (≈ 0)"),
                ("ΔE(NM − FiM)", "+386.9",    "meV / atom"),
                ("Moment",        "1.93",     "μB / atom"),
                ("V local",       "−1.06",    "μB  (FiM pattern)"),
            ],
            "verdict": ("Magnetic; FiM pattern confirmed", "#1971c2"),
        },
        {
            "formula": "Fe₆Co₂Ge",
            "header": "trigonal · P3m1 · 9 atoms",
            "model": [
                ("Ordering",   "FM",        "100% confidence"),
                ("Moment",     "1.98",      "μB / atom"),
                ("T_c",        "459",       "K"),
                ("E_hull",     "0.022",     "eV / atom"),
            ],
            "dft": [
                ("Ground state",  "FM",       "FM clearly lowest"),
                ("ΔE(FiM − FM)", "+244.7",    "meV / atom*"),
                ("ΔE(NM − FM)",  "+422.9",    "meV / atom"),
                ("Moment",        "1.92",     "μB / atom"),
            ],
            "verdict": ("FM confirmed → MAE follow-up", OK),
        },
    ]

    n = len(candidates)
    fig, axes = plt.subplots(1, n, figsize=(17, 10))

    for ax, cand in zip(axes, candidates):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Outer card
        ax.add_patch(plt.Rectangle((0.015, 0.015), 0.97, 0.97,
                                    facecolor="white", edgecolor=GRID,
                                    linewidth=1.6, transform=ax.transAxes))

        # Header band
        ax.add_patch(plt.Rectangle((0.015, 0.86), 0.97, 0.125,
                                    facecolor=INK, edgecolor="none",
                                    transform=ax.transAxes))
        ax.text(0.5, 0.935, cand["formula"],
                fontsize=28, fontweight="bold", color="white",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(0.5, 0.88, cand["header"],
                fontsize=12, color="#cbd5dc",
                ha="center", va="center", transform=ax.transAxes)

        # MODEL block
        ax.add_patch(plt.Rectangle((0.015, 0.50), 0.97, 0.35,
                                    facecolor="#f0f7f9", edgecolor="none",
                                    transform=ax.transAxes))
        ax.text(0.06, 0.81, "MODEL PREDICTION",
                fontsize=12, fontweight="700", color=ACCENT,
                ha="left", va="center", transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor=ACCENT,
                          boxstyle="round,pad=0.3", linewidth=1.3))
        for i, (k, v, sub) in enumerate(cand["model"]):
            y = 0.72 - i * 0.052
            ax.text(0.07, y, k,
                    fontsize=12, color=MUTED,
                    ha="left", va="center", transform=ax.transAxes)
            ax.text(0.58, y, v,
                    fontsize=17, fontweight="bold", color=ACCENT,
                    ha="right", va="center", transform=ax.transAxes,
                    family="DejaVu Sans Mono")
            ax.text(0.60, y, sub,
                    fontsize=11, color=MUTED, style="italic",
                    ha="left", va="center", transform=ax.transAxes)

        # DFT block
        n_dft = len(cand["dft"])
        block_top = 0.48
        block_h = 0.34
        ax.add_patch(plt.Rectangle((0.015, block_top - block_h), 0.97, block_h,
                                    facecolor="#fdf6ee", edgecolor="none",
                                    transform=ax.transAxes))
        ax.text(0.06, block_top - 0.035, "DFT RESULT  (QE 7.4.1)",
                fontsize=12, fontweight="700", color=WARN,
                ha="left", va="center", transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor=WARN,
                          boxstyle="round,pad=0.3", linewidth=1.3))
        row_step = 0.052 if n_dft <= 4 else 0.046
        for i, (k, v, sub) in enumerate(cand["dft"]):
            y = block_top - 0.10 - i * row_step
            ax.text(0.07, y, k,
                    fontsize=12, color=MUTED,
                    ha="left", va="center", transform=ax.transAxes)
            ax.text(0.58, y, v,
                    fontsize=17, fontweight="bold", color=WARN,
                    ha="right", va="center", transform=ax.transAxes,
                    family="DejaVu Sans Mono")
            ax.text(0.60, y, sub,
                    fontsize=11, color=MUTED, style="italic",
                    ha="left", va="center", transform=ax.transAxes)

        # Verdict pill
        verdict_text, verdict_color = cand["verdict"]
        ax.text(0.5, 0.06, "✓ " + verdict_text,
                fontsize=13, fontweight="700", color="white",
                ha="center", va="center", transform=ax.transAxes,
                bbox=dict(facecolor=verdict_color, edgecolor="none",
                          boxstyle="round,pad=0.5"))

    fig.suptitle("Model prediction vs DFT validation — three shortlisted candidates",
                 fontsize=18, fontweight="bold", color=INK, y=0.985)
    fig.text(0.5, 0.012,
             "* Fe₆Co₂Ge FiM run did not fully converge; last-step energy quoted. NM and converged FM still clearly separate them.",
             fontsize=10, color=MUTED, style="italic", ha="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.04, wspace=0.04)
    save(fig, "12_pred_vs_dft_cards.png")


if __name__ == "__main__":
    figure_funnel()
    figure_ordering_donut()
    figure_top5_table()
    figure_dft_ordering_energies()
    figure_moment_pred_vs_dft()
    figure_ordering_probs()
    figure_pred_vs_dft_cards()
