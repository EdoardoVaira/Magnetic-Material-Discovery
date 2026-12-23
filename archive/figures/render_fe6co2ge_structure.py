"""Render Fe6Co2Ge crystal structure for the paper.
Loads the GNoME CIF and produces a two-panel ball-and-stick figure:
  left  — side view [100] showing the layered stacking along c
  right — top view [001] showing the trigonal symmetry

Usage:
  python render_fe6co2ge_structure.py
Outputs: figures/fe6co2ge_structure.pdf  (vector)
          figures/fe6co2ge_structure.png (raster, 600 dpi)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.patches import FancyBboxPatch
from pymatgen.core import Structure
from pymatgen.core.periodic_table import Element

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
CIF_PATH = PROJECT / "validation" / "fe6co2ge_qe" / "fe6co2ge_gnome.cif"
OUT_DIR = PROJECT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
FE_COLOR = "#c9462c"       # rust red
CO_COLOR = "#0b7285"       # teal
GE_COLOR = "#5c6f7b"       # slate grey
BOND_COLOR = "#b0bec5"     # light grey bonds
CELL_COLOR = "#cfd8dc"     # cell edges
BACKGROUND = "white"

# Covalent radii (pm) for atom sphere scaling
COVALENT = {"Fe": 132, "Co": 126, "Ge": 122}

# ---------------------------------------------------------------------------
# MPL setup
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.facecolor": BACKGROUND,
})

# ---------------------------------------------------------------------------
# Load structure
# ---------------------------------------------------------------------------
struct = Structure.from_file(str(CIF_PATH))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_bonds(struct, tol=0.15):
    """Return list of (i, j) for atoms within covalent-radius + tol."""
    bonds = []
    for i, site_i in enumerate(struct):
        r_i = COVALENT.get(str(site_i.specie), 130) / 100.0  # pm -> Angstrom
        for j, site_j in enumerate(struct):
            if j <= i:
                continue
            r_j = COVALENT.get(str(site_j.specie), 130) / 100.0
            d = site_i.distance(site_j)
            if d < r_i + r_j + tol:
                bonds.append((i, j))
    return bonds


def get_supercell_frac_coords(struct, nx=1, ny=1, nz=1):
    """Return fractional coords + species for a supercell expansion."""
    species = []
    coords = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for site in struct:
                    fc = site.frac_coords + np.array([i, j, k])
                    fc = fc / np.array([nx, ny, nz])
                    species.append(str(site.specie))
                    coords.append(fc)
    return species, np.array(coords)


def frac_to_cart(frac_coords, lattice):
    """Convert fractional to Cartesian coordinates."""
    return frac_coords @ lattice.matrix


# ---------------------------------------------------------------------------
# Draw helper — sphere scatter via size-graded circles
# ---------------------------------------------------------------------------

def draw_sphere(ax, center, radius, color, resolution=16):
    """Draw a shaded 3D-looking sphere at *center* using concentric circles."""
    x, y, z = center
    # Draw a sequence of filled circles from back to front hemisphere
    # Simple approach: draw a single circle with edge shading
    # For proper 3D spheres in mpl, we approximate with a hexbin or scatter
    pass  # We'll use scatter with the right size — simpler and cleaner


def draw_atom(ax, pos, species, scale=300):
    """Add an atom scatter point with size from covalent radius."""
    r = COVALENT.get(species, 130) / 100.0  # Angstrom
    color = {"Fe": FE_COLOR, "Co": CO_COLOR, "Ge": GE_COLOR}[species]
    s = (r * 2) ** 2 * scale  # scatter size in points^2
    ax.scatter(*pos, s=s, c=color, edgecolors="none", alpha=0.95, zorder=3)


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def render():
    # Build 1x1x2 supercell so we see inter-cell bonding and the full layered motif
    frac_coords = []
    species_list = []
    for i in range(2):
        for site in struct:
            fc = site.frac_coords.copy()
            fc[2] = (fc[2] + i) / 2.0  # stack along c in [0,1]
            frac_coords.append(fc)
            species_list.append(str(site.specie))
    frac_coords = np.array(frac_coords)
    cart_coords = frac_to_cart(frac_coords, struct.lattice)

    # Lattice vectors for the 1x1x2 supercell
    a_vec, b_vec, c_vec = struct.lattice.matrix[0], struct.lattice.matrix[1], struct.lattice.matrix[2] * 2

    # Unit cell corner
    origin = np.array([0.0, 0.0, 0.0])

    # Get bonds in the 1x1x2 cell
    # Simple distance-based bonding
    bonds = []
    for i in range(len(species_list)):
        r_i = COVALENT.get(species_list[i], 130) / 100.0
        for j in range(i + 1, len(species_list)):
            r_j = COVALENT.get(species_list[j], 130) / 100.0
            d = np.linalg.norm(cart_coords[i] - cart_coords[j])
            if d < r_i + r_j + 0.15:
                bonds.append((i, j))

    print(f"Atoms: {len(species_list)}, Bonds: {len(bonds)}")
    for sp in ["Fe", "Co", "Ge"]:
        print(f"  {sp}: {species_list.count(sp)}")

    # -----------------------------------------------------------------------
    # Figure
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(12, 6.5))

    # -- Left panel: side view [100] ----------------------------------------
    ax_side = fig.add_subplot(1, 2, 1, projection="3d")
    _draw_panel(ax_side, cart_coords, species_list, bonds,
                a_vec, b_vec, c_vec, origin,
                elev=10, azim=-65,
                title="Side view — layered stacking along $c$")

    # -- Right panel: top view [001] ----------------------------------------
    ax_top = fig.add_subplot(1, 2, 2, projection="3d")
    _draw_panel(ax_top, cart_coords, species_list, bonds,
                a_vec, b_vec, c_vec, origin,
                elev=90, azim=0,
                title="Top view — trigonal $P3m1$ symmetry")

    # -- Legend -------------------------------------------------------------
    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=FE_COLOR,
                   markersize=14, label="Fe"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CO_COLOR,
                   markersize=14, label="Co"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GE_COLOR,
                   markersize=14, label="Ge"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=3, frameon=False, fontsize=13,
               bbox_to_anchor=(0.5, 0.02))

    # -- Title --------------------------------------------------------------
    fig.suptitle(r"Fe$_6$Co$_2$Ge  —  $P3m1$  ·  $a = 4.027\ \mathrm{\AA}$  ·  $c = 7.461\ \mathrm{\AA}$",
                 fontsize=18, fontweight="bold", y=0.96)

    # -- Save ---------------------------------------------------------------
    for fmt in ("pdf", "png"):
        path = OUT_DIR / f"fe6co2ge_structure.{fmt}"
        fig.savefig(path)
        print(f"  saved {path}")

    plt.close(fig)


def _draw_panel(ax, cart, species, bonds, a_vec, b_vec, c_vec, origin,
                elev, azim, title):
    """Draw one panel: atoms + bonds + cell edges."""
    # Draw cell edges
    _draw_cell_edges(ax, a_vec, b_vec, c_vec, origin)

    # Draw bonds
    for i, j in bonds:
        p1, p2 = cart[i], cart[j]
        ax.plot3D([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                  color=BOND_COLOR, lw=2.0, alpha=0.7, zorder=1)

    # Draw atoms on top (so they occlude bonds)
    for pos, sp in zip(cart, species):
        r = COVALENT.get(sp, 130) / 100.0
        color = {"Fe": FE_COLOR, "Co": CO_COLOR, "Ge": GE_COLOR}[sp]
        s = (r * 1.8) ** 2 * 350
        ax.scatter(pos[0], pos[1], pos[2], s=s, c=color,
                   edgecolors="none", alpha=0.95, zorder=4, rasterized=True)

    # View
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)

    # Clean up axes
    ax.set_axis_off()
    ax.grid(False)
    ax.xaxis.pane.set_visible(False)
    ax.yaxis.pane.set_visible(False)
    ax.zaxis.pane.set_visible(False)
    ax.xaxis.pane.set_edgecolor("none")
    ax.yaxis.pane.set_edgecolor("none")
    ax.zaxis.pane.set_edgecolor("none")

    # Equal aspect ratio
    _set_axes_equal(ax, cart)


def _draw_cell_edges(ax, a_vec, b_vec, c_vec, origin):
    """Draw the unit-cell edges as thin grey lines."""
    o = origin
    corners = [
        o,
        o + a_vec,
        o + b_vec,
        o + a_vec + b_vec,
        o + c_vec,
        o + a_vec + c_vec,
        o + b_vec + c_vec,
        o + a_vec + b_vec + c_vec,
    ]
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5),
        (2, 3), (2, 6), (3, 7), (4, 5), (4, 6),
        (5, 7), (6, 7),
    ]
    for i, j in edges:
        ax.plot3D([corners[i][0], corners[j][0]],
                  [corners[i][1], corners[j][1]],
                  [corners[i][2], corners[j][2]],
                  color=CELL_COLOR, lw=0.8, alpha=0.6, zorder=0)


def _set_axes_equal(ax, points):
    """Set 3D axes to equal aspect ratio based on point extent."""
    x = points[:, 0]; y = points[:, 1]; z = points[:, 2]
    max_range = max(np.ptp(x), np.ptp(y), np.ptp(z)) / 2.0
    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    render()
