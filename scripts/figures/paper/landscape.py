#!/usr/bin/env python3
"""Predicted Magnetic Landscape of the public GNoME near-hull release.

Generates the data-mining / landscape figures + tables for the paper from the
flattened full-554k screening output (data/gnome_screen/landscape.csv).

Figures (paper/figures/):
  landscape_fig1_census_funnel.{pdf,png}   ordering census + discovery funnel
  landscape_fig2_periodic_enrichment.{pdf,png}  element enrichment heatmap
  landscape_fig3_symmetry_texture.{pdf,png} crystal-system x ordering + site-moment cancellation
  landscape_fig4_pareto.{pdf,png}           stability/moment/Tc Pareto scatter
Tables:
  paper/tables/landscape_top_refree.{csv,tex}
Console: ordering diversity + entropy summary stats.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "data/gnome_screen/landscape.csv"
FIGDIR = ROOT / "paper/figures"
TABDIR = ROOT / "paper/tables"
FIGDIR.mkdir(parents=True, exist_ok=True)
TABDIR.mkdir(parents=True, exist_ok=True)

RARE_EARTH = {"Sc","Y","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu"}
ORDER = ["NM","FM","FiM","AFM"]
OCOLOR = {"NM":"#b0b4ba","FM":"#d1495b","FiM":"#edae49","AFM":"#3a86ff"}

# ---- global style -----------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica","Arial","DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.9, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "axes.grid": False,
})

def save(fig, name):
    for ext in ("pdf","png"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")

# ---- load -------------------------------------------------------------------
print("loading", CSV)
df = pd.read_csv(CSV)
N = len(df)
print(f"  {N:,} structures")
df["elem_list"] = df["elements"].fillna("").str.split(";")
df["re_free"] = ~df["elem_list"].apply(lambda es: any(e in RARE_EARTH for e in es))
df["is_mag"] = df["predicted_ordering"].isin(["FM","FiM"])
df["metallic"] = df["predicted_band_gap"] < 0.1
df["noncubic"] = df["crystal_system"].str.lower() != "cubic"
for c in ["predicted_transition_temperature","predicted_moment_per_atom",
          "predicted_energy_above_hull","predicted_is_magnetic_probability"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ============================================================ FIG 1
def fig1_census_funnel():
    counts = df["predicted_ordering"].value_counts().reindex(ORDER).fillna(0).astype(int)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 5.0),
                                   gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.32))
    # Panel A: ordering census
    y = np.arange(len(ORDER))[::-1]
    axA.barh(y, [counts[o] for o in ORDER], color=[OCOLOR[o] for o in ORDER],
             edgecolor="white", height=0.74)
    for yi, o in zip(y, ORDER):
        c = counts[o]
        axA.text(c + N*0.012, yi, f"{c:,}  ({100*c/N:.1f}%)", va="center", fontsize=10.5)
    axA.set_yticks(y); axA.set_yticklabels(ORDER, fontweight="bold")
    axA.set_xlim(0, N*0.78); axA.set_xlabel("structures")
    axA.set_title("a   Predicted magnetic ordering census", loc="left")
    axA.text(0.97, 0.06, f"N = {N:,}\n{100*(counts['FM']+counts['FiM']+counts['AFM'])/N:.0f}% magnetic",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=9.5, color="#444")
    axA.xaxis.set_major_formatter(lambda v,_: f"{v/1000:.0f}k" if v else "0")

    # Panel B: discovery funnel (cumulative)
    stages = []
    m = pd.Series(True, index=df.index)
    def step(label, cond):
        nonlocal m
        m = m & cond
        stages.append((label, int(m.sum())))
    stages.append(("public GNoME near-hull", N))
    step("predicted magnetic (FM/FiM)", df["is_mag"])
    step("high-confidence ($p_{mag}\\geq$0.5)", df["predicted_is_magnetic_probability"] >= 0.5)
    step("near-hull ($E_{hull}\\leq$0.05)", df["predicted_energy_above_hull"] <= 0.05)
    step("rare-earth-free", df["re_free"])
    step("metallic (gap$<$0.1 eV)", df["metallic"])
    step("moment $\\geq$1 $\\mu_B$/atom", df["predicted_moment_per_atom"] >= 1.0)
    step("predicted $T_c\\geq$300 K", df["predicted_transition_temperature"] >= 300)
    step("non-cubic (anisotropy-capable)", df["noncubic"])
    labels = [s[0] for s in stages]; vals = [s[1] for s in stages]
    yy = np.arange(len(stages))[::-1]
    cmap = plt.cm.viridis(np.linspace(0.12, 0.9, len(stages)))
    MH = 0.40                                   # max half-width
    for yi, (lab, v), col in zip(yy, stages, cmap):
        half = max((v / N) * MH, 0.012)         # min width so tiny stages still show
        axB.add_patch(FancyBboxPatch((-half, yi-0.32), 2*half, 0.64,
            boxstyle="round,pad=0.002,rounding_size=0.015", linewidth=0, facecolor=col))
        axB.text(-(MH+0.06), yi, lab, ha="right", va="center", fontsize=9.0)
        axB.text(MH+0.06, yi, f"{v:,}", ha="left", va="center", fontsize=9.0, fontweight="bold")
    axB.set_xlim(-2.55, 1.25); axB.set_ylim(-0.7, len(stages)-0.3); axB.axis("off")
    axB.set_title("b   Hard-magnet discovery funnel", loc="left", x=0.30)
    fig.suptitle("Predicted magnetic landscape of the public GNoME near-hull release",
                 x=0.06, ha="left", fontsize=13.5, fontweight="bold")
    save(fig, "landscape_fig1_census_funnel")
    return labels, vals

# ============================================================ FIG 2
def fig2_periodic_enrichment():
    from pymatgen.core import Element
    # element frequency in all vs in magnetic subset
    mag = df[df["is_mag"]]
    def freq(frame):
        s = {}
        for es in frame["elem_list"]:
            for e in set(es):
                if e: s[e] = s.get(e,0)+1
        return s
    fa, fm = freq(df), freq(mag)
    na, nm = len(df), len(mag)
    enr = {}
    for e in fa:
        if fa[e] < 50:  # ignore ultra-rare elements (noise)
            continue
        p_all = fa[e]/na
        p_mag = fm.get(e,0)/nm
        enr[e] = (p_mag/p_all) if p_all>0 else np.nan
    # positions
    def pos(sym):
        try:
            el = Element(sym); Z = el.Z
        except Exception:
            return None
        if 57 <= Z <= 71:   return (8, 3 + (Z-57))      # lanthanides
        if 89 <= Z <= 103:  return (9, 3 + (Z-89))      # actinides
        return (el.row, el.group)
    vals = np.array([np.log2(v) for v in enr.values() if np.isfinite(v) and v>0])
    vmax = np.nanpercentile(np.abs(vals), 98) if len(vals) else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = plt.cm.RdBu_r
    fig, ax = plt.subplots(figsize=(13, 6.4))
    for e, v in enr.items():
        p = pos(e)
        if p is None or not np.isfinite(v) or v<=0: continue
        r, g = p
        color = cmap(norm(np.log2(v)))
        ax.add_patch(Rectangle((g, -r), 0.92, 0.92, facecolor=color, edgecolor="#3a3a3a", lw=0.6))
        txt = "white" if abs(norm(np.log2(v))-0.5)>0.32 else "#222"
        ax.text(g+0.46, -r+0.58, e, ha="center", va="center", fontsize=8.4, fontweight="bold", color=txt)
        ax.text(g+0.46, -r+0.28, f"{v:.1f}×", ha="center", va="center", fontsize=6.0, color=txt)
    ax.set_xlim(0.5, 19); ax.set_ylim(-9.6, 0.4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Element enrichment in predicted FM/FiM candidates vs. the full release",
                 loc="left", fontsize=13)
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01,
                      ticks=[-vmax,0,vmax])
    cb.ax.set_yticklabels([f"{0.5**0:.0f}".replace("1","depleted"), "1× (baseline)", "enriched"])
    cb.set_label("enrichment factor  (log scale)")
    save(fig, "landscape_fig2_periodic_enrichment")

# ============================================================ FIG 3
def fig3_symmetry_texture():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.8, 5.0),
                                   gridspec_kw=dict(width_ratios=[1.05,1], wspace=0.28))
    systems = ["cubic","hexagonal","trigonal","tetragonal","orthorhombic","monoclinic","triclinic"]
    cs = df["crystal_system"].str.lower()
    mat = np.zeros((len(systems), len(ORDER)))
    tot = np.zeros(len(systems))
    for i,s in enumerate(systems):
        sub = df[cs==s]
        tot[i] = len(sub)
        vc = sub["predicted_ordering"].value_counts()
        for j,o in enumerate(ORDER):
            mat[i,j] = vc.get(o,0)
    frac = mat / np.clip(mat.sum(1, keepdims=True),1,None)
    im = axA.imshow(frac, cmap="magma", aspect="auto", vmin=0, vmax=1)
    axA.set_xticks(range(len(ORDER))); axA.set_xticklabels(ORDER, fontweight="bold")
    axA.set_yticks(range(len(systems)))
    axA.set_yticklabels([f"{s}\n({int(t):,})" for s,t in zip(systems,tot)], fontsize=9)
    for i in range(len(systems)):
        for j in range(len(ORDER)):
            v=frac[i,j]
            axA.text(j,i,f"{100*v:.0f}%",ha="center",va="center",fontsize=8.5,
                     color="white" if v<0.55 else "black")
    axA.set_title("a   Ordering fraction by crystal system", loc="left")
    cb=fig.colorbar(im, ax=axA, fraction=0.046, pad=0.02); cb.set_label("fraction of system")

    # Panel B: site-moment cancellation by ordering (box plots, no clip artifact)
    df["cancel"] = df["predicted_site_moment_abs_mean"].abs() - df["predicted_moment_per_atom"].abs()
    classes = ["FM","FiM","AFM"]
    data = [df[df["predicted_ordering"]==o]["cancel"].dropna().values for o in classes]
    up = float(np.nanpercentile(np.concatenate(data), 96))
    bp = axB.boxplot(data, widths=0.62, showfliers=False, patch_artist=True,
                     medianprops=dict(color="black", lw=1.7),
                     whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    for patch, o in zip(bp["boxes"], classes):
        patch.set_facecolor(OCOLOR[o]); patch.set_alpha(0.78); patch.set_edgecolor("#444")
    for i, (o, d) in enumerate(zip(classes, data), start=1):
        axB.text(i, np.median(d), f" {np.median(d):.2f}", va="center", ha="left", fontsize=8.5)
    axB.set_xticks([1,2,3])
    axB.set_xticklabels([f"{o}\n(n={len(d):,})" for o,d in zip(classes,data)], fontweight="bold")
    axB.set_ylim(-0.05, up)
    axB.set_ylabel(r"local-moment cancellation  $\langle|m_i|\rangle - |m_{\rm bulk}|$  ($\mu_B$/atom)")
    axB.set_title("b   Local-moment texture: aligned (FM) → compensated (FiM/AFM)".replace("→","to"), loc="left")
    save(fig, "landscape_fig3_symmetry_texture")

# ============================================================ FIG 4
def fig4_pareto():
    mag = df[df["is_mag"]].copy()
    mag = mag[(mag["predicted_energy_above_hull"] >= -0.003) &
              (mag["predicted_energy_above_hull"] <= 0.1)]
    ymax = float(mag["predicted_moment_per_atom"].quantile(0.999))
    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    # context: full FM/FiM population as a soft grey density (no overplotting, no colorbar)
    ax.hexbin(mag["predicted_energy_above_hull"], mag["predicted_moment_per_atom"].clip(0, ymax),
              gridsize=60, bins="log", cmap="Greys", mincnt=1, linewidths=0, alpha=0.55, zorder=1)
    # foreground: the RE-free, anisotropy-capable, near-hull, metallic, high-moment pool, coloured by Tc
    pool = mag[(mag["re_free"]) & (mag["noncubic"]) & (mag["metallic"]) &
               (mag["predicted_energy_above_hull"] <= 0.05) &
               (mag["predicted_moment_per_atom"] >= 1.0)]
    pool = pool.sort_values("predicted_transition_temperature")  # high-Tc drawn on top
    sc = ax.scatter(pool["predicted_energy_above_hull"],
                    pool["predicted_moment_per_atom"].clip(0, ymax),
                    c=pool["predicted_transition_temperature"].clip(0, 800),
                    cmap="plasma", s=15, edgecolors="black", lw=0.2, vmin=0, vmax=800, zorder=4)
    ax.axhline(1.0, color="#999", lw=0.8, ls=":", zorder=2)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02); cb.set_label("predicted $T_c$ (K)")
    ax.set_xlabel("predicted energy above hull  (eV/atom)")
    ax.set_ylabel(r"predicted moment  ($\mu_B$/atom)")
    ax.set_xlim(-0.003, 0.1); ax.set_ylim(0, ymax)
    ax.set_title("Stability–moment–$T_c$ landscape of predicted magnets", loc="left")
    ax.text(0.985, 0.965,
            f"grey: all predicted FM/FiM (n={len(mag):,})\n"
            f"points: RE-free anisotropy-capable\nnear-hull pool (n={len(pool):,})",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.6, color="#333")
    save(fig, "landscape_fig4_pareto")

# ============================================================ TABLE 1
RADIOACTIVE = {"Tc","Pm","Po","At","Rn","Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf"}
NOBLE = {"Ru","Rh","Pd","Os","Ir","Pt","Au"}
def table1_top_refree():
    df["radioactive_free"] = ~df["elem_list"].apply(lambda es: any(e in RADIOACTIVE for e in es))
    df["noble_free"] = ~df["elem_list"].apply(lambda es: any(e in NOBLE for e in es))
    pool = df[(df["re_free"]) & (df["radioactive_free"]) & (df["is_mag"]) &
              (df["predicted_energy_above_hull"]<=0.05) &
              (df["metallic"]) & (df["predicted_moment_per_atom"]>=1.0) &
              (df["predicted_transition_temperature"]>=300) & (df["noncubic"])].copy()
    print(f"  pool: {len(pool):,} RE-free + non-radioactive; "
          f"{int(pool['noble_free'].sum()):,} also noble-metal-free")
    # prioritise genuinely practical (noble-metal-free) candidates, then moment x Tc
    pool = pool.sort_values(["noble_free","predicted_moment_per_atom",
                             "predicted_transition_temperature"], ascending=False)
    top = pool.head(20)
    keep = ["formula","material_id","predicted_ordering","noble_free",
            "predicted_moment_per_atom","predicted_transition_temperature",
            "predicted_energy_above_hull","crystal_system","space_group"]
    out = top[keep].copy()
    out.to_csv(TABDIR/"landscape_top_refree.csv", index=False)
    # latex
    ren = {"formula":"Formula","material_id":"GNoME ID","predicted_ordering":"Order",
           "noble_free":"Noble-free","predicted_moment_per_atom":"$m$ ($\\mu_B$/at)",
           "predicted_transition_temperature":"$T_c$ (K)","predicted_energy_above_hull":"$E_{hull}$",
           "crystal_system":"System","space_group":"SG"}
    lx = out.rename(columns=ren)
    lx["Noble-free"]=lx["Noble-free"].map(lambda v:"yes" if v else "no")
    lx["$m$ ($\\mu_B$/at)"]=lx["$m$ ($\\mu_B$/at)"].map(lambda v:f"{v:.2f}")
    lx["$T_c$ (K)"]=lx["$T_c$ (K)"].map(lambda v:f"{v:.0f}")
    lx["$E_{hull}$"]=lx["$E_{hull}$"].map(lambda v:f"{v:.3f}")
    (TABDIR/"landscape_top_refree.tex").write_text(
        lx.to_latex(index=False, escape=False, column_format="llccccrll"))
    print(f"  wrote landscape_top_refree.csv/.tex (pool size {len(pool):,}, showing top {len(top)})")

# ============================================================ STATS
def stats():
    counts = df["predicted_ordering"].value_counts()
    mag = counts.get("FM",0)+counts.get("FiM",0)+counts.get("AFM",0)
    p = df[["p_NM","p_FM","p_FiM","p_AFM"]].clip(1e-12,1).to_numpy()
    H = -(p*np.log(p)).sum(1) / np.log(4)   # normalized entropy 0..1
    print("\n=== landscape summary stats ===")
    print(f"  total: {len(df):,}")
    print(f"  NM:    {counts.get('NM',0):,} ({100*counts.get('NM',0)/len(df):.1f}%)")
    print(f"  magnetic (FM/FiM/AFM): {mag:,} ({100*mag/len(df):.1f}%)")
    print(f"  of magnetic, non-FM (FiM/AFM): {100*(counts.get('FiM',0)+counts.get('AFM',0))/max(mag,1):.1f}%")
    print(f"  high-confidence (entropy<0.3): {(H<0.3).sum():,} ({100*(H<0.3).mean():.1f}%)")
    print(f"  ambiguous (entropy>0.7, active-learning targets): {(H>0.7).sum():,}")
    print(f"  rare-earth-free: {df['re_free'].sum():,}")

if __name__ == "__main__":
    print("\n[fig1]"); fig1_census_funnel()
    print("[fig2]"); fig2_periodic_enrichment()
    print("[fig3]"); fig3_symmetry_texture()
    print("[fig4]"); fig4_pareto()
    print("[table1]"); table1_top_refree()
    stats()
    print("\nDONE.")
