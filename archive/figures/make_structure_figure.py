"""Render Fe6Co2Ge crystal structure for the paper — ball-and-stick, two views.

Side view along [100] shows the layered stacking along c.
Top view along [001] shows trigonal symmetry.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

CIF_PATH = Path(__file__).resolve().parent.parent / "validation" / "fe6co2ge_qe" / "fe6co2ge_gnome.cif"
OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- colours ----------------------------------------------------------------
INK = "#1f2933"
MUTED = "#6b7280"

ELEMENT_COLORS = {
    "Fe": "#c9462c",   # rust red
    "Co": "#0b7285",   # teal
    "Ge": "#5a5a5a",   # dark grey
}

ELEMENT_RADII = {
    "Fe": 0.45,
    "Co": 0.42,
    "Ge": 0.48,
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


# --- load and symmetrise ----------------------------------------------------
structure = Structure.from_file(str(CIF_PATH))
sga = SpacegroupAnalyzer(structure, symprec=0.01)
conv = sga.get_conventional_standard_structure()

# Extract elements from the conventional cell's sites
elements = [site.species.elements[0].symbol for site in conv.sites]

# Build a 2x2x2 supercell so the layered motif reads clearly
scale = (2, 2, 2)
supercell = conv.copy()
supercell.make_supercell(scale)
coords = supercell.cart_coords
# Replicate element list to match supercell
elements = elements * (scale[0] * scale[1] * scale[2])


# --- helper: draw bonds -----------------------------------------------------
def find_bonds(coords_cart, elements_list, max_bond=2.9):
    """Return (i, j) pairs within max_bond distance (Angstrom)."""
    bonds = []
    n = len(coords_cart)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(coords_cart[i] - coords_cart[j])
            if 0.1 < d <= max_bond:
                bonds.append((i, j))
    return bonds


bonds = find_bonds(coords, elements)


def draw_bonds(ax, coords_cart, bonds_list, alpha=0.55):
    for i, j in bonds_list:
        ri = coords_cart[i]
        rj = coords_cart[j]
        ax.plot3D(
            [ri[0], rj[0]], [ri[1], rj[1]], [ri[2], rj[2]],
            color="#6b7280", lw=0.7, alpha=alpha, zorder=0,
        )


def draw_atoms(ax, coords_cart, elements_list):
    for el, color in ELEMENT_COLORS.items():
        mask = [e == el for e in elements_list]
        if not any(mask):
            continue
        xyz = coords_cart[mask]
        ax.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2],
            s=ELEMENT_RADII[el] * 200,
            c=color, edgecolors="white", linewidths=0.3,
            alpha=0.95, zorder=2, label=el,
        )


# --- Figure: two-panel ------------------------------------------------------
fig = plt.figure(figsize=(12, 7.2))

# Left panel: side view along [100] → shows layering along c
ax1 = fig.add_subplot(1, 2, 1, projection="3d")

# Rotate so the view is along the a-axis (b-c plane visible)
# We'll use a view that shows the layered structure.
# The lattice: trigonal with a≈b, c longer, γ=120°.
# View along [100]: eye looks down the a-axis.
# In Cartesian: a is near the x-axis, b has x,y components, c is along z.
# We want to see the c-axis vertical, so we set elevation appropriately.

draw_bonds(ax1, coords, bonds)
draw_atoms(ax1, coords, elements)

# Set view: looking along a (side view), c-axis vertical
ax1.view_init(elev=15, azim=0)
ax1.set_xlabel("x (Å)")
ax1.set_ylabel("y (Å)")
ax1.set_zlabel("z (Å)")
ax1.set_title("Side view  ~[100]", fontweight="bold", color=INK, pad=12)
ax1.legend(
    loc="upper right", frameon=True, fontsize=9,
    markerscale=0.8, borderpad=0.5,
)

# Right panel: top view along [001] → trigonal symmetry
ax2 = fig.add_subplot(1, 2, 2, projection="3d")
draw_bonds(ax2, coords, bonds, alpha=0.35)
draw_atoms(ax2, coords, elements)

ax2.view_init(elev=88, azim=-60)
ax2.set_xlabel("x (Å)")
ax2.set_ylabel("y (Å)")
ax2.set_zlabel("z (Å)")
ax2.set_title("Top view  ~[001]", fontweight="bold", color=INK, pad=12)

# --- shared styling ---------------------------------------------------------
for ax in (ax1, ax2):
    ax.xaxis.set_pane_color((1, 1, 1, 0.0))
    ax.yaxis.set_pane_color((1, 1, 1, 0.0))
    ax.zaxis.set_pane_color((1, 1, 1, 0.0))
    ax.xaxis._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 0.6)
    ax.yaxis._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 0.6)
    ax.zaxis._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 0.6)
    ax.set_box_aspect([1.0, 1.0, 1.15])
    ax.dist = 11.5

fig.suptitle(
    "Fe$_6$Co$_2$Ge  ·  $P3m1$  ·  trigonal layered structure",
    fontsize=13, fontweight="bold", color=INK, y=0.98,
)

out = OUT_DIR / "fe6co2ge_structure.pdf"
fig.savefig(out)
plt.close(fig)
print(f"wrote {out}  ({out.stat().st_size / 1024:.0f} KB)")

# Also a PNG for quick preview
png = OUT_DIR / "fe6co2ge_structure.png"
fig.savefig(png, dpi=300)
print(f"wrote {png}")
