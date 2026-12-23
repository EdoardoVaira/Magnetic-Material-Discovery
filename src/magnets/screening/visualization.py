"""Interactive 3D crystal structure figures (Plotly)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from pymatgen.core import Element, Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

CPK_COLORS: dict[str, str] = {
    "H": "#FFFFFF", "He": "#D9FFFF",
    "Li": "#CC80FF", "Be": "#C2FF00", "B": "#FFB5B5", "C": "#909090",
    "N": "#3050F8", "O": "#FF0D0D", "F": "#90E050", "Ne": "#B3E3F5",
    "Na": "#AB5CF2", "Mg": "#8AFF00", "Al": "#BFA6A6", "Si": "#F0C8A0",
    "P": "#FF8000", "S": "#FFFF30", "Cl": "#1FF01F", "Ar": "#80D1E3",
    "K": "#8F40D4", "Ca": "#3DFF00", "Sc": "#E6E6E6", "Ti": "#BFC2C7",
    "V": "#A6A6AB", "Cr": "#8A99C7", "Mn": "#9C7AC7", "Fe": "#E06633",
    "Co": "#F090A0", "Ni": "#50D050", "Cu": "#C88033", "Zn": "#7D80B0",
    "Ga": "#C28F8F", "Ge": "#668F8F", "As": "#BD80E3", "Se": "#FFA100",
    "Br": "#A62929", "Kr": "#5CB8D1",
    "Rb": "#702EB0", "Sr": "#00FF00", "Y": "#94FFFF", "Zr": "#94E0E0",
    "Nb": "#73C2C9", "Mo": "#54B5B5", "Tc": "#3B9E9E", "Ru": "#248F8F",
    "Rh": "#0A7D8C", "Pd": "#006985", "Ag": "#C0C0C0", "Cd": "#FFD98F",
    "In": "#A67573", "Sn": "#668080", "Sb": "#9E63B5", "Te": "#D47A00",
    "I": "#940094", "Xe": "#429EB0",
    "Cs": "#57178F", "Ba": "#00C900", "La": "#70D4FF",
    "Ce": "#FFFFC7", "Pr": "#D9FFC7", "Nd": "#C7FFC7", "Pm": "#A3FFC7",
    "Sm": "#8FFFC7", "Eu": "#61FFC7", "Gd": "#45FFC7", "Tb": "#30FFC7",
    "Dy": "#1FFFC7", "Ho": "#00FF9C", "Er": "#00E675", "Tm": "#00D452",
    "Yb": "#00BF38", "Lu": "#00AB24",
    "Hf": "#4DC2FF", "Ta": "#4DA6FF", "W": "#2194D6", "Re": "#267DAB",
    "Os": "#266696", "Ir": "#175487", "Pt": "#D0D0E0", "Au": "#FFD123",
    "Hg": "#B8B8D0", "Tl": "#A6544D", "Pb": "#575961", "Bi": "#9E4FB5",
    "Ac": "#70ABFA", "Th": "#00BAFF", "Pa": "#00A1FF", "U": "#008FFF",
}

COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "He": 0.28,
    "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06, "K": 2.03, "Ca": 1.76,
    "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32,
    "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20,
    "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16, "Rb": 2.20, "Sr": 1.95,
    "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Ru": 1.46, "Rh": 1.42,
    "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39,
    "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44, "Ba": 2.15, "La": 2.07,
    "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96,
    "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87,
    "Lu": 1.87, "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44,
    "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46,
    "Bi": 1.48, "Th": 2.06, "U": 1.96,
}

_FALLBACK_PALETTE = [
    "#0B6E4F", "#C84C09", "#355070", "#6D597A", "#D1495B",
    "#3A86FF", "#FFB703", "#2A9D8F", "#5C677D", "#B56576",
]


@dataclass(frozen=True)
class DisplayStructure:
    symbols: list[str]
    positions: np.ndarray
    cell_lattice: np.ndarray
    repeat_factors: tuple[int, int, int]
    space_group: str | None
    bond_pairs: list[tuple[int, int]]


def create_crystal_figure(
    *,
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    title: str,
) -> go.Figure:
    display = _prepare_display_structure(
        atomic_numbers=np.asarray(atomic_numbers, dtype=int),
        positions=np.asarray(positions, dtype=float),
        lattice=np.asarray(lattice, dtype=float),
    )
    figure = go.Figure()
    unique_symbols = sorted(set(display.symbols))

    cx, cy, cz = _unit_cell_lines(display.cell_lattice)
    figure.add_trace(
        go.Scatter3d(
            x=cx, y=cy, z=cz,
            mode="lines",
            name="Unit cell",
            hoverinfo="skip",
            showlegend=False,
            line={"color": "rgba(248, 241, 231, 0.16)", "width": 1},
        )
    )

    if display.bond_pairs:
        bx, by, bz = _bond_segments(display.positions, display.bond_pairs)
        figure.add_trace(
            go.Scatter3d(
                x=bx, y=by, z=bz,
                mode="lines",
                name="Bonds",
                hoverinfo="skip",
                line={"color": "rgba(125, 189, 255, 0.58)", "width": 4},
                showlegend=False,
            )
        )

    for symbol in unique_symbols:
        mask = np.array([s == symbol for s in display.symbols])
        pts = display.positions[mask]
        hover_text = [
            f"{symbol}<br>x={c[0]:.2f} A<br>y={c[1]:.2f} A<br>z={c[2]:.2f} A"
            for c in pts
        ]
        figure.add_trace(
            go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                name=symbol,
                hovertemplate="%{text}<extra></extra>",
                text=hover_text,
                marker={
                    "size": _element_size(symbol),
                    "color": _element_color(symbol),
                    "line": {"color": "rgba(248, 241, 231, 0.35)", "width": 0.5},
                    "opacity": 0.95,
                },
            )
        )
    for axis_trace in _cartesian_axes_traces(display.cell_lattice):
        figure.add_trace(axis_trace)

    subtitle_parts = []
    if display.repeat_factors != (1, 1, 1):
        view_label = "x".join(str(v) for v in display.repeat_factors)
        subtitle_parts.append(f"{view_label} supercell")
        subtitle_parts.append("pale frame = one cell")
    else:
        subtitle_parts.append("single standardized cell")
    if display.space_group:
        subtitle_parts.append(f"space group {display.space_group}")
    subtitle = " · ".join(subtitle_parts)

    figure.update_layout(
        title={"text": title, "x": 0.02, "font": {"size": 16, "color": "#F8F1E7"}},
        margin={"l": 0, "r": 0, "t": 36, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        autosize=True,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.02,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(12, 22, 34, 0.55)",
            "font": {"color": "#F8F1E7", "size": 11},
        },
        scene={
            "aspectmode": "data",
            "bgcolor": "rgba(0,0,0,0)",
            "xaxis": _axis_style(),
            "yaxis": _axis_style(),
            "zaxis": _axis_style(),
            "camera": {"eye": {"x": 1.6, "y": 1.25, "z": 0.9}},
            "domain": {"x": [0, 1], "y": [0.05, 1]},
        },
        annotations=[
            {
                "xref": "paper", "yref": "paper",
                "x": 0.02, "y": 0.02,
                "showarrow": False, "align": "left",
                "font": {"size": 11, "color": "#C8C0B5"},
                "text": subtitle,
            }
        ],
    )
    return figure


def _axis_style() -> dict[str, object]:
    return {
        "showbackground": True,
        "backgroundcolor": "rgba(248, 241, 231, 0.04)",
        "gridcolor": "rgba(248, 241, 231, 0.10)",
        "zerolinecolor": "rgba(248, 241, 231, 0.16)",
        "title": "",
        "showticklabels": False,
    }


def _element_color(symbol: str) -> str:
    if symbol in CPK_COLORS:
        return CPK_COLORS[symbol]
    digest = hashlib.md5(symbol.encode("utf-8")).hexdigest()
    return _FALLBACK_PALETTE[int(digest, 16) % len(_FALLBACK_PALETTE)]


def _element_size(symbol: str) -> float:
    radius = COVALENT_RADII.get(symbol, 1.2)
    return max(6.0, min(20.0, 5.0 + 6.5 * radius))


def _prepare_display_structure(
    *,
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
) -> DisplayStructure:
    symbols = [Element.from_Z(int(z)).symbol for z in atomic_numbers]

    structure = Structure(
        lattice=Lattice(lattice),
        species=symbols,
        coords=positions,
        coords_are_cartesian=True,
    )
    for i in range(len(structure)):
        frac = structure[i].frac_coords % 1.0
        structure[i] = structure[i].species, frac

    space_group: str | None = None
    for symprec in [1e-2, 5e-2, 1e-1]:
        try:
            analyzer = SpacegroupAnalyzer(structure, symprec=symprec, angle_tolerance=5.0)
            conv = analyzer.get_conventional_standard_structure()
            space_group = analyzer.get_space_group_symbol()
            structure = conv
            break
        except Exception:
            continue

    for i in range(len(structure)):
        frac = structure[i].frac_coords % 1.0
        structure[i] = structure[i].species, frac

    cell_lattice = np.asarray(structure.lattice.matrix, dtype=float)

    repeat = _repeat_factors(len(structure))
    if repeat != (1, 1, 1):
        supercell = structure.copy()
        supercell.make_supercell(repeat)
        sc_symbols = [site.specie.symbol for site in supercell]
        sc_positions = np.asarray(supercell.cart_coords, dtype=float)
        bond_pairs = _compute_in_cell_bonds(sc_positions)
        return DisplayStructure(
            symbols=sc_symbols,
            positions=sc_positions,
            cell_lattice=cell_lattice,
            repeat_factors=repeat,
            space_group=space_group,
            bond_pairs=bond_pairs,
        )

    cell_symbols, cell_positions = _expand_boundary_images(structure)
    bond_pairs = _compute_in_cell_bonds(cell_positions)

    return DisplayStructure(
        symbols=cell_symbols,
        positions=cell_positions,
        cell_lattice=cell_lattice,
        repeat_factors=(1, 1, 1),
        space_group=space_group,
        bond_pairs=bond_pairs,
    )


def _repeat_factors(num_sites: int) -> tuple[int, int, int]:
    if num_sites <= 4:
        return (3, 3, 3)
    if num_sites <= 8:
        return (2, 2, 2)
    if num_sites <= 16:
        return (2, 2, 1)
    return (1, 1, 1)


def _expand_boundary_images(
    structure: Structure,
    *,
    tolerance: float = 1e-6,
) -> tuple[list[str], np.ndarray]:
    lattice_matrix = np.asarray(structure.lattice.matrix, dtype=float)
    display_symbols: list[str] = []
    display_positions: list[np.ndarray] = []
    seen: set[tuple[str, tuple[float, float, float]]] = set()

    for site in structure:
        frac = np.mod(site.frac_coords, 1.0)
        axis_shifts: list[tuple[float, ...]] = []
        for value in frac:
            if np.isclose(value, 0.0, atol=tolerance):
                axis_shifts.append((0.0, 1.0))
            else:
                axis_shifts.append((0.0,))

        for shift_x in axis_shifts[0]:
            for shift_y in axis_shifts[1]:
                for shift_z in axis_shifts[2]:
                    display_frac = frac + np.array([shift_x, shift_y, shift_z], dtype=float)
                    display_frac = np.clip(display_frac, 0.0, 1.0)
                    key = (
                        site.specie.symbol,
                        tuple(np.round(display_frac, decimals=8)),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    display_symbols.append(site.specie.symbol)
                    display_positions.append(display_frac @ lattice_matrix)

    return display_symbols, np.asarray(display_positions, dtype=float)


def _compute_in_cell_bonds(
    positions: np.ndarray,
) -> list[tuple[int, int]]:
    num_sites = len(positions)
    if num_sites <= 1:
        return []

    deltas = positions[:, None, :] - positions[None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    np.fill_diagonal(distances, np.inf)

    nearest_neighbor_distance = np.min(distances, axis=1)
    finite_nn = nearest_neighbor_distance[np.isfinite(nearest_neighbor_distance)]
    if finite_nn.size == 0:
        return []

    bond_pairs: list[tuple[int, int]] = []
    for i in range(num_sites):
        for j in range(i + 1, num_sites):
            local_cutoff = 1.12 * max(nearest_neighbor_distance[i], nearest_neighbor_distance[j])
            if distances[i, j] <= local_cutoff:
                bond_pairs.append((i, j))
    return bond_pairs


def _cartesian_axes_traces(lattice: np.ndarray) -> list[go.Scatter3d]:
    axis_length = max(1.0, 0.18 * float(np.max(np.linalg.norm(lattice, axis=1))))
    origin = np.zeros(3, dtype=float)
    axes = [
        ("x", "#E76F51", np.array([axis_length, 0.0, 0.0], dtype=float)),
        ("y", "#2A9D8F", np.array([0.0, axis_length, 0.0], dtype=float)),
        ("z", "#3A86FF", np.array([0.0, 0.0, axis_length], dtype=float)),
    ]

    traces: list[go.Scatter3d] = []
    for label, color, endpoint in axes:
        traces.append(
            go.Scatter3d(
                x=[origin[0], endpoint[0]],
                y=[origin[1], endpoint[1]],
                z=[origin[2], endpoint[2]],
                mode="lines",
                name=f"{label}-axis",
                hoverinfo="skip",
                showlegend=False,
                line={"color": color, "width": 5},
            )
        )
        traces.append(
            go.Scatter3d(
                x=[endpoint[0]],
                y=[endpoint[1]],
                z=[endpoint[2]],
                mode="text",
                text=[label],
                hoverinfo="skip",
                showlegend=False,
                textfont={"color": color, "size": 12},
            )
        )
    return traces


def _bond_segments(
    positions: np.ndarray,
    bond_pairs: list[tuple[int, int]],
) -> tuple[list[float], list[float], list[float]]:
    x_vals: list[float] = []
    y_vals: list[float] = []
    z_vals: list[float] = []
    for i, j in bond_pairs:
        x_vals.extend([positions[i, 0], positions[j, 0], None])
        y_vals.extend([positions[i, 1], positions[j, 1], None])
        z_vals.extend([positions[i, 2], positions[j, 2], None])
    return x_vals, y_vals, z_vals


def _unit_cell_lines(
    lattice: np.ndarray,
) -> tuple[list[float], list[float], list[float]]:
    origin = np.zeros(3, dtype=float)
    a, b, c = np.asarray(lattice, dtype=float)
    vertices = np.array([
        origin,
        origin + a,
        origin + b,
        origin + c,
        origin + a + b,
        origin + a + c,
        origin + b + c,
        origin + a + b + c,
    ])
    edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5),
        (2, 4), (2, 6),
        (3, 5), (3, 6),
        (4, 7), (5, 7), (6, 7),
    ]
    x_vals: list[float] = []
    y_vals: list[float] = []
    z_vals: list[float] = []
    for s, e in edges:
        x_vals.extend([vertices[s, 0], vertices[e, 0], None])
        y_vals.extend([vertices[s, 1], vertices[e, 1], None])
        z_vals.extend([vertices[s, 2], vertices[e, 2], None])
    return x_vals, y_vals, z_vals
