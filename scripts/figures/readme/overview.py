"""Render the README overview figure in light and dark versions.

Everything drawn is project data: the crystal is the GNoME Fe6Co2Ge cell, the predictions come from
the March 2026 screening shortlist, and the dot field is the ordering census of the full 554,054
structure screen (paper/screening.tex). Standard library only; needs Chrome and a GPU.

Usage:   python scripts/figures/readme/overview.py
Outputs: docs/assets/overview-light.png, docs/assets/overview-dark.png
"""
from __future__ import annotations

import base64
import csv
import math
import subprocess
import tempfile
from pathlib import Path

from crystal import render_cell
from structure import BOND_CUTOFF, OUT, ROOT, cartesian, find_chrome, read_atoms

SHORTLIST = ROOT / "runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/top30_low_cost.csv"
MATERIAL_ID = "9d7cf9b43f"

W, H, SCALE = 1200, 500, 2

# Used when runs/ is absent (it is not in git). Same values as the shortlist row.
FALLBACK = {
    "predicted_ordering": "FM", "predicted_moment_per_atom": "1.983643",
    "predicted_energy_above_hull": "0.022378", "predicted_formation_energy_per_atom": "-0.115793",
    "predicted_band_gap": "5e-06", "predicted_transition_temperature": "459.146729",
}
CENSUS = {"AFM": 6675, "FiM": 58509, "FM": 118369, "NM": 370501}
NAMES = {"NM": "Nonmagnetic", "FM": "Ferromagnetic", "FiM": "Ferrimagnetic", "AFM": "Antiferromagnetic"}

THEMES = {
    "light": {
        "bg": "#ffffff", "ink": "#191919", "muted": "#5f6368", "rule": "#e6e8eb", "plane": "#257de0", "plane_op": 0.055, "arrow": "#9aa3af",
        "ramp": ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"],
        "NM": "#d3d8df", "FM": "#257de0", "FiM": "#f47230", "AFM": "#00b894",
        "Fe": ("#7ea6ff", "#2f66ee", "#1b44c4"), "Co": ("#c3adff", "#8a5cf0", "#6338cf"),
        "Ge": ("#ffffff", "#e3e8f0", "#b3bccb"),
    },
    "dark": {
        "bg": "#0d1117", "ink": "#f0f3f6", "muted": "#9da7b3", "rule": "#262d36", "plane": "#338ced", "plane_op": 0.10, "arrow": "#667180",
        "ramp": ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
        "NM": "#3a434f", "FM": "#338ced", "FiM": "#e76624", "AFM": "#00a888",
        "Fe": ("#7ea6ff", "#2560f5", "#1338b4"), "Co": ("#c3adff", "#8a5cf0", "#5a34bd"),
        "Ge": ("#ffffff", "#b4bcc8", "#717b89"),
    },
}


def read_prediction() -> dict[str, str]:
    if SHORTLIST.exists():
        with SHORTLIST.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["material_id"] == MATERIAL_ID:
                    return row
    return FALLBACK


def text(x, y, content, *, size=15, fill="ink", weight=400, anchor="start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="var(--{fill})">{content}</text>')


def network(x0, cy) -> str:
    """Five message-passing layers. Nodes are the nine atoms, edges join atoms that are bonded."""
    atoms = read_atoms()
    points = [cartesian(*a[1:]) for a in atoms]

    def bonded(i, j):
        shifts = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        return any(math.dist(points[i], cartesian(atoms[j][1] + a, atoms[j][2] + b, atoms[j][3] + c)) < BOND_CUTOFF
                   for a, b, c in shifts)

    def place(layer, u, v):
        return x0 + layer * 52 + u * 62, cy + 128 - v * 222 - u * 34

    column = {0.0: 0.2, 0.333333: 0.5, 0.666666: 0.8}
    nodes = [(column[round(a[1], 6)], 0.12 + 0.76 * (a[3] - 0.11) / 0.89) for a in atoms]
    out = []
    for layer in range(5):
        corners = " ".join("{:.1f},{:.1f}".format(*place(layer, u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)))
        out.append(f'<polygon points="{corners}" fill="var(--plane)" fill-opacity="var(--plane-op)" '
                   'stroke="var(--plane)" stroke-opacity=".28" stroke-linejoin="round"/>')
        spots = [place(layer, *n) for n in nodes]
        for i in range(9):
            for j in range(9):
                if i == j or not bonded(i, j):
                    continue
                (x1, y1), (x2, y2) = spots[i], spots[j]
                if i < j:
                    out.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="var(--r{layer})" '
                               'stroke-opacity=".55" stroke-width="1.1"/>')
                if layer < 4:
                    x3, y3 = place(layer + 1, *nodes[j])
                    out.append(f'<path d="M{x1:.1f} {y1:.1f}C{x1 + 26:.1f} {y1:.1f} {x3 - 26:.1f} {y3:.1f} '
                               f'{x3:.1f} {y3:.1f}" stroke="var(--r{layer})" stroke-opacity=".16" fill="none"/>')
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="var(--r{layer})" stroke="var(--bg)" '
                'stroke-width="1.4"/>' for x, y in spots]
    return "".join(out)


def predictions(x, y, width) -> str:
    row = read_prediction()
    value = lambda key: float(row[key])  # noqa: E731
    lines = [
        ("Ordering", NAMES[row["predicted_ordering"]].lower(), ""),
        ("Moment", f"{value('predicted_moment_per_atom'):.2f}", "μB/atom"),
        ("Site moments", "", "one per atom"),
        ("Above hull", f"{value('predicted_energy_above_hull'):.3f}", "eV/atom"),
        ("Formation", f"{value('predicted_formation_energy_per_atom'):.3f}".replace("-", "−"), "eV/atom"),
        ("Band gap", f"{value('predicted_band_gap'):.2f}", "eV"),
        ("Transition temp.", f"{value('predicted_transition_temperature'):.0f}", "K"),
    ]
    out = []
    for i, (label, number, unit) in enumerate(lines):
        base = y + i * 37
        if i:
            out.append(f'<path d="M{x} {base - 24}H{x + width}" stroke="var(--rule)"/>')
        out.append(text(x, base, label, fill="muted"))
        tail = f'<tspan font-weight="400" font-size="13" fill="var(--muted)"> {unit}</tspan>' if unit else ""
        out.append(text(x + width, base, number + tail, weight=600, anchor="end"))
    return "".join(out)


def census(cx, cy, radius) -> str:
    """One dot per 1,000 structures, rounded by largest remainder."""
    total = sum(CENSUS.values())
    dots = round(total / 1000)
    counts = {k: int(v / 1000) for k, v in CENSUS.items()}
    for key in sorted(CENSUS, key=lambda k: -(CENSUS[k] % 1000))[: dots - sum(counts.values())]:
        counts[key] += 1
    order = [key for key in ("AFM", "FiM", "FM", "NM") for _ in range(counts[key])]
    step, golden = radius / math.sqrt(dots), math.pi * (3 - math.sqrt(5))
    return "".join(
        f'<circle cx="{cx + step * math.sqrt(i + 0.5) * math.cos(i * golden):.1f}" '
        f'cy="{cy + step * math.sqrt(i + 0.5) * math.sin(i * golden):.1f}" r="3.7" fill="var(--{key})"/>'
        for i, key in enumerate(order))


def arrow(x, y) -> str:
    return (f'<path d="M{x - 13} {y}H{x + 12}M{x + 5} {y - 7}L{x + 12} {y}L{x + 5} {y + 7}" fill="none" '
            'stroke="var(--arrow)" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>')


def legend(x, y, fill, label, count="") -> str:
    out = f'<circle cx="{x + 5}" cy="{y - 5}" r="5" fill="{fill}"/>' + text(x + 17, y, label, size=14, fill="muted")
    return out + (text(x + 250, y, count, size=14, weight=600, anchor="end") if count else "")


def figure(cell: bytes) -> str:
    mid = 186
    encoded = base64.b64encode(cell).decode()
    columns = [
        (24, "Crystal structure", "Atoms, neighbours and", "bond directions as a graph"),
        (312, "Equivariant network", "5 message-passing layers,", "trained on 158,855 crystals"),
        (640, "Seven targets, one pass", "Shown: model predictions", "for Fe₆Co₂Ge"),
        (926, "554,054 GNoME structures", "Predicted ordering.", "One dot is 1,000 structures"),
    ]
    out = [f'<image x="-24" y="20" width="320" height="320" href="data:image/png;base64,{encoded}"/>',
           network(312, mid), predictions(640, 80, 214), census(1051, 158, 116)]
    out += [arrow(x, mid) for x in (270, 611, 890)]
    for i, element in enumerate(("Fe", "Co", "Ge")):
        out.append(legend(24 + i * 62, 356, f"url(#{element})", element))
    for i, key in enumerate(("NM", "FM", "FiM", "AFM")):
        out.append(legend(926, 312 + i * 22, f"var(--{key})", NAMES[key], f"{CENSUS[key]:,}"))
    for x, title, first, second in columns:
        out += [text(x, 426, title, size=19, weight=600), text(x, 451, first, fill="muted"),
                text(x, 472, second, fill="muted")]
    return "".join(out)


def page(theme: dict, cell: bytes) -> str:
    variables = {k: v for k, v in theme.items() if isinstance(v, str)}
    variables |= {f"r{i}": c for i, c in enumerate(theme["ramp"])} | {"plane-op": theme["plane_op"]}
    gradients = "".join(
        f'<radialGradient id="{e}" cx=".36" cy=".30" r=".78"><stop offset="0" stop-color="{theme[e][0]}"/>'
        f'<stop offset=".5" stop-color="{theme[e][1]}"/><stop offset="1" stop-color="{theme[e][2]}"/></radialGradient>'
        for e in ("Fe", "Co", "Ge"))
    css = ";".join(f"--{k}:{v}" for k, v in variables.items())
    return (f'<!doctype html><meta charset="utf-8"><style>:root{{{css}}}body{{margin:0;background:var(--bg)}}'
            'svg{display:block;font-family:"Google Sans",Inter,system-ui,"Helvetica Neue",Arial,sans-serif}</style>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
            f'<defs>{gradients}</defs>{figure(cell)}</svg>')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    chrome = find_chrome()
    for name, theme in THEMES.items():
        with tempfile.TemporaryDirectory() as tmp:
            html, png = Path(tmp) / "figure.html", OUT / f"overview-{name}.png"
            html.write_text(page(theme, render_cell(name)), encoding="utf-8")
            subprocess.run(
                [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}/profile",
                 f"--force-device-scale-factor={SCALE}", f"--window-size={W},{H}", f"--screenshot={png}",
                 html.as_uri()],
                check=True, capture_output=True, timeout=60)
            print(f"wrote {png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
