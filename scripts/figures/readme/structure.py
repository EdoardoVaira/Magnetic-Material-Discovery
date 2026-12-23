"""Shared helpers for the README figures: the Fe6Co2Ge structure, paths and Chrome lookup."""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/assets"
CIF = ROOT / "validation/fe6co2ge_qe/fe6co2ge_gnome.cif"
CELL_A, CELL_C = 4.026667, 7.461256
BOND_CUTOFF = 2.75


def read_atoms() -> list[tuple[str, float, float, float]]:
    """Element and fractional coordinates of the nine atoms in the cell."""
    atoms = []
    for line in CIF.read_text().splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0] in ("Fe", "Co", "Ge"):
            atoms.append((parts[0], *(float(v) for v in parts[3:6])))
    assert len(atoms) == 9
    return atoms


def cartesian(fx, fy, fz):
    return CELL_A * (fx - 0.5 * fy), CELL_A * math.sqrt(3) / 2 * fy, CELL_C * fz


def find_chrome() -> str:
    mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    found = os.environ.get("CHROME") or (mac if Path(mac).exists() else None)
    found = found or shutil.which("google-chrome") or shutil.which("chromium")
    if not found:
        raise SystemExit("Chrome not found. Set CHROME to its path.")
    return found
