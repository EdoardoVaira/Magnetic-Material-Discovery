"""Draw the two README diagrams: how the model works, and what the search found.

The crystal is the GNoME Fe6Co2Ge cell and the circle areas are to scale. Standard library only; needs Chrome.
Uses Google Sans Flex from Google Fonts when online, otherwise a system font.

Usage:   python scripts/figures/readme/diagrams.py
Outputs: docs/assets/method.png, docs/assets/search.png
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

from structure import BOND_CUTOFF, OUT, ROOT, cartesian, find_chrome, read_atoms

SCALE = 2.4
INK, GREY, LINE, BLUE = "#202124", "#5f6368", "#80868b", "#4285f4"
WASH, PALE, MID, GREEN = "#eef4fe", "#d2e3fc", "#8ab4f8", "#ceead6"
ATOMS = {"Fe": (PALE, 10.5), "Co": (MID, 10.0), "Ge": (GREEN, 11.5)}

# docs/RESULTS.md: ordering census of the full screen, and the strict shortlist.
SCREENED, MAGNETIC, SHORTLIST = 554_054, 118_369 + 58_509 + 6_675, 285
TARGETS = ("Magnetic ordering", "Magnetic moment", "Moment on each atom", "Energy above hull",
           "Formation energy", "Band gap", "Transition temperature")


def text(x, y, content, size=13.0, fill=GREY, weight=400, anchor="middle") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{content}</text>')


def box(x, y, w, h, fill="#fff", radius=6.0) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{BLUE}"/>'


def disc(x, y, r, fill, stroke=BLUE) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}"/>'


def wire(points, *, head=True, tail=False, colour=LINE) -> str:
    """Right-angled connector with rounded corners, a small arrow head and an optional dot at its start."""
    path = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    for before, corner, after in zip(points, points[1:], points[2:]):
        ends = []
        for other in (before, after):
            reach = min(8.0, math.dist(corner, other) / 2) / math.dist(corner, other)
            ends.append((corner[0] + (other[0] - corner[0]) * reach, corner[1] + (other[1] - corner[1]) * reach))
        path += "L{:.1f} {:.1f}".format(*ends[0]) + "Q{:.1f} {:.1f} {:.1f} {:.1f}".format(*corner, *ends[1])
    (x0, y0), (x, y) = points[-2:]
    path += f"L{x:.1f} {y:.1f}"
    out = f'<path d="{path}" fill="none" stroke="{colour}"/>'
    if head:
        turn = math.degrees(math.atan2(y - y0, x - x0))
        out += f'<path d="M0 0L-5 -2.6V2.6Z" fill="{colour}" transform="translate({x:.1f} {y:.1f}) rotate({turn:.0f})"/>'
    if tail:
        out += f'<circle cx="{points[0][0]:.1f}" cy="{points[0][1]:.1f}" r="2" fill="{colour}"/>'
    return out


def crystal(cx, cy, size) -> str:
    """The unit cell seen from slightly above, painted back to front."""
    spin, tilt = math.radians(-73), math.radians(14)
    sites = {(e, tuple(round(v, 3) for v in cartesian(x + i, y + j, z + k))) for e, x, y, z in read_atoms()
             for i in (0, 1) for j in (0, 1) for k in (-1, 0)
             if x + i <= 1.001 and y + j <= 1.001 and -0.01 <= z + k <= 1.001}
    middle = cartesian(0.5, 0.5, 0.5)

    def project(p):
        x, y, z = (a - b for a, b in zip(p, middle))
        side, deep = -x * math.sin(spin) + y * math.cos(spin), x * math.cos(spin) + y * math.sin(spin)
        up = z * math.cos(tilt) - deep * math.sin(tilt)
        return cx + size * side, cy - size * up, deep * math.cos(tilt) + z * math.sin(tilt)

    items = []
    ordered = sorted(sites)
    for i, (element, p) in enumerate(ordered):
        x, y, depth = project(p)
        fill, r = ATOMS[element]
        items.append((depth, disc(x, y, r, fill)))
        for _, q in ordered[i + 1:]:
            if math.dist(p, q) < BOND_CUTOFF:
                u, v, deep = project(q)
                items.append((min(depth, deep) - 0.01, f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" stroke="{BLUE}"/>'))
    return "".join(shape for _, shape in sorted(items))


def neighbourhood(cx, cy) -> str:
    """One atom and the neighbours it exchanges messages with."""
    ring = [("Fe", -78, 45), ("Co", -28, 47), ("Fe", 18, 44), ("Fe", 66, 47), ("Ge", 118, 45), ("Fe", 168, 46),
            ("Fe", 226, 45)]
    spots = [(e, cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for e, a, r in ring]
    out = [f'<path d="M{cx} {cy}L{x:.1f} {y:.1f}" stroke="{BLUE}"/>' for _, x, y in spots]
    for (_, x, y), (_, u, v) in zip(spots, spots[1:] + spots[:1]):
        out.append(f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" stroke="{MID}" stroke-dasharray="2 2.5"/>')
    out += [disc(x, y, 9.5, ATOMS[e][0]) for e, x, y in spots]
    return "".join(out) + disc(cx, cy, 13, BLUE)


def layers(x, cy) -> str:
    """Five message-passing layers, getting deeper."""
    shades = ("#e8f0fe", "#c6dafc", "#9ec1fa", "#709ff7", "#4285f4")
    return "".join(box(x + i * 21, cy - 52, 14, 104, shade, 7) for i, shade in enumerate(shades))


def method() -> tuple[int, int, str]:
    mid, out = 176, []
    out.append(text(68, 72, "Training data", 15, INK, 500))
    for y, label in ((mid - 48, "Materials Project"), (mid, "JARVIS"), (mid + 48, "MAGNDATA")):
        out += [box(8, y - 17, 120, 34), text(68, y + 4.5, label)]
        out.append(wire([(128, y), (150, y), (150, mid), (174, mid)] if y != mid else [(128, mid), (174, mid)],
                        head=y == mid))
    out += [box(174, 40, 520, 290, WASH, 10), text(434, 72, "One equivariant graph network", 15, INK, 500)]
    out += [crystal(252, mid + 2, 15.6), wire([(322, mid), (358, mid)]), neighbourhood(424, mid),
            wire([(488, mid), (524, mid)]), layers(552, mid)]
    for x, first, second in ((252, "Crystal", "structure"), (424, "Each atom and", "its neighbours"),
                             (601, "Five rounds of", "message passing")):
        out += [text(x, 288, first), text(x, 305, second)]
    out.append(wire([(662, mid), (740, mid)], head=False))
    out.append(text(884, 28, "Seven predictions", 15, INK, 500))
    for i, label in enumerate(TARGETS):
        y = mid + (i - 3) * 41
        out.append(wire([(740, mid), (752, mid), (752, y), (792, y)] if y != mid else [(740, mid), (792, mid)]))
        out += [box(792, y - 15, 184, 30), text(884, y + 4.5, label)]
    return 984, 346, "".join(out)


def search() -> tuple[int, int, str]:
    """Nested circles whose areas are proportional to the counts."""
    cx, floor, big = 240, 412, 196.0
    radius = {n: big * math.sqrt(n / SCREENED) for n in (SCREENED, MAGNETIC, SHORTLIST)}
    base = {SCREENED: floor, MAGNETIC: floor - 22, SHORTLIST: floor - 22 - radius[MAGNETIC] + radius[SHORTLIST]}
    out = [f'<circle cx="{cx}" cy="{base[n] - radius[n]:.1f}" r="{radius[n]:.2f}" fill="{fill}"/>'
           for n, fill in ((SCREENED, PALE), (MAGNETIC, MID), (SHORTLIST, "#174ea6"))]
    centre = {n: base[n] - radius[n] for n in radius}

    def edge(n, y):
        return cx + math.sqrt(radius[n] ** 2 - (y - centre[n]) ** 2)

    rows = (
        (SCREENED, 100, "Crystals screened", "GNoME near-hull release"),
        (MAGNETIC, 224, "Predicted magnetic", "118,369 ferromagnetic, 58,509 ferrimagnetic, 6,675 antiferromagnetic"),
        (SHORTLIST, 348, "Shortlisted", "Rare-earth-free, metallic, non-cubic, near-stable, magnetic above room temperature"),
    )
    x = 526
    for n, y, label, note in rows:
        route = [(x - 18, y), (cx, y), (cx, base[n] + 2)] if n == SHORTLIST else [(x - 18, y), (edge(n, y) + 1, y)]
        out.append(wire(route, tail=True))
        out += [text(x, y - 1, f"{n:,}", 27, INK, 500, "start"), text(x, y + 21, label, 14, INK, 400, "start"),
                text(x, y + 40, note, 12, GREY, 400, "start")]
    return 984, 428, "".join(out)


def save(name: str, drawing: tuple[int, int, str]) -> None:
    w, h, body = drawing
    page = ('<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
            'family=Google+Sans+Flex:wght@400;500&display=block"><style>body{margin:0;background:#fff}svg{display:block;'
            'font-family:"Google Sans Flex","Google Sans",Inter,system-ui,"Helvetica Neue",Arial,sans-serif}</style>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{body}</svg>')
    path = OUT / f"{name}.png"
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "figure.html"
        html.write_text(page, encoding="utf-8")
        subprocess.run(
            [find_chrome(), "--headless=new", "--hide-scrollbars", f"--user-data-dir={tmp}/profile",
             f"--force-device-scale-factor={SCALE}", f"--window-size={w},{h}", "--virtual-time-budget=6000",
             f"--screenshot={path}", html.as_uri()], check=True, capture_output=True, timeout=60)
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    save("method", method())
    save("search", search())


if __name__ == "__main__":
    main()
