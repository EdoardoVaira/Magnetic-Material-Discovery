"""Downloaders and loaders for Materials Project, JARVIS, MAGNDATA, NEMAD and CIF sets.

JARVIS-DFT 3D: ~40k materials with DFT-computed properties.
  Download: https://figshare.com/articles/dataset/jdft_3d-12-12-2022_json/21828416
  Or via Python: from jarvis.db.figshare import data; entries = data('dft_3d')
  Each entry has: jid, atoms (lattice_mat, coords, elements), formation_energy_peratom,
  optb88vdw_bandgap, magmom_oszicar, ehull, formula, spg_number, etc.

CIF + Tc sets (NEMAD+ICSD, MAGNDATA, etc.): a directory of CIF files with a
companion CSV/JSON mapping filename/material_id -> Tc/TN.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import urllib.parse
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pymatgen.core import Structure
from tqdm.auto import tqdm

from magnets.data.records import (
    BENCHMARK_SUMMARY_FIELDS,
    MAGNETIC_ORDERING_CLASSES,
    MOMENT_SUMMARY_FIELDS,
    MaterialsProjectRecord,
    _optional_float,
    _optional_float_list,
    infer_ordering_from_site_moments,
    normalize_ordering_label,
    structure_as_serializable_dict,
)
from magnets.utils import ensure_parent_dir


def download_materials_project_records(
    *,
    api_key: str | None = None,
    chunk_size: int = 500,
    num_chunks: int = 20,
    min_sites: int = 1,
    max_sites: int = 40,
    magnetic_threshold: float = 0.1,
    max_nonmagnetic_ratio: float | None = 2.0,
    seed: int = 7,
) -> list[MaterialsProjectRecord]:
    from mp_api.client import MPRester

    resolved_api_key = api_key or os.getenv("MP_API_KEY")
    if not resolved_api_key:
        raise ValueError("Set MP_API_KEY or pass api_key explicitly.")

    records: list[MaterialsProjectRecord] = []
    with MPRester(resolved_api_key) as rester:
        docs = rester.materials.summary.search(
            **_mp_search_kwargs(
                min_sites=min_sites,
                max_sites=max_sites,
                chunk_size=chunk_size,
                num_chunks=num_chunks,
                fields=MOMENT_SUMMARY_FIELDS,
            )
        )
        for doc in tqdm(docs, desc="Downloading Materials Project records", unit="material"):
            try:
                records.append(MaterialsProjectRecord.from_summary_doc(doc))
            except ValueError:
                continue

    return balance_records(
        records,
        magnetic_threshold=magnetic_threshold,
        max_nonmagnetic_ratio=max_nonmagnetic_ratio,
        seed=seed,
    )


def download_materials_project_benchmark_records(
    *,
    api_key: str | None = None,
    chunk_size: int = 500,
    num_chunks: int = 20,
    min_sites: int = 1,
    max_sites: int = 40,
    magnetic_threshold: float = 0.1,
    max_nonmagnetic_ratio: float | None = 2.0,
    max_energy_above_hull: float | None = 0.1,
    require_known_ordering: bool = False,
    exclude_theoretical: bool = False,
    include_site_moments: bool = False,
    require_site_moments: bool = False,
    magnetism_chunk_size: int = 1000,
    seed: int = 7,
) -> list[MaterialsProjectRecord]:
    from mp_api.client import MPRester

    resolved_api_key = api_key or os.getenv("MP_API_KEY")
    if not resolved_api_key:
        raise ValueError("Set MP_API_KEY or pass api_key explicitly.")

    records: list[MaterialsProjectRecord] = []
    with MPRester(resolved_api_key) as rester:
        docs = rester.materials.summary.search(
            **_mp_search_kwargs(
                min_sites=min_sites,
                max_sites=max_sites,
                chunk_size=chunk_size,
                num_chunks=num_chunks,
                fields=BENCHMARK_SUMMARY_FIELDS,
            )
        )
        for doc in tqdm(docs, desc="Downloading magnetic benchmark records", unit="material"):
            try:
                record = MaterialsProjectRecord.from_summary_doc(doc)
            except ValueError:
                continue

            if max_energy_above_hull is not None:
                if record.energy_above_hull is None or record.energy_above_hull > max_energy_above_hull:
                    continue
            if require_known_ordering and record.ordering not in MAGNETIC_ORDERING_CLASSES:
                continue
            if exclude_theoretical and record.is_theoretical:
                continue
            records.append(record)

        if include_site_moments or require_site_moments:
            records = _attach_site_moments(
                records,
                rester=rester,
                chunk_size=magnetism_chunk_size,
            )

    if require_site_moments:
        records = [
            record
            for record in records
            if record.site_moments is not None and len(record.site_moments) == record.num_sites
        ]

    return balance_records(
        records,
        magnetic_threshold=magnetic_threshold,
        max_nonmagnetic_ratio=max_nonmagnetic_ratio,
        seed=seed,
    )


def download_materials_project_masked_records(
    *,
    api_key: str | None = None,
    chunk_size: int = 500,
    num_chunks: int = 120,
    min_sites: int = 1,
    max_sites: int = 40,
    max_energy_above_hull: float | None = None,
    exclude_theoretical: bool = False,
    include_site_moments: bool = True,
    magnetism_chunk_size: int = 1000,
) -> list[MaterialsProjectRecord]:
    from mp_api.client import MPRester

    resolved_api_key = api_key or os.getenv("MP_API_KEY")
    if not resolved_api_key:
        raise ValueError("Set MP_API_KEY or pass api_key explicitly.")

    records: list[MaterialsProjectRecord] = []
    with MPRester(resolved_api_key) as rester:
        docs = rester.materials.summary.search(
            **_mp_search_kwargs(
                min_sites=min_sites,
                max_sites=max_sites,
                chunk_size=chunk_size,
                num_chunks=num_chunks,
                fields=BENCHMARK_SUMMARY_FIELDS,
            )
        )
        for doc in tqdm(docs, desc="Downloading masked MP records", unit="material"):
            try:
                record = MaterialsProjectRecord.from_summary_doc_partial(doc)
            except ValueError:
                continue

            if max_energy_above_hull is not None:
                if record.energy_above_hull is None or record.energy_above_hull > max_energy_above_hull:
                    continue
            if exclude_theoretical and record.is_theoretical:
                continue
            records.append(record)

        if include_site_moments:
            records = _attach_site_moments(
                records,
                rester=rester,
                chunk_size=magnetism_chunk_size,
            )

    return [record for record in records if record.has_any_label]


def balance_records(
    records: list[MaterialsProjectRecord],
    *,
    magnetic_threshold: float,
    max_nonmagnetic_ratio: float | None,
    seed: int,
) -> list[MaterialsProjectRecord]:
    if max_nonmagnetic_ratio is None:
        return records

    magnetic: list[MaterialsProjectRecord] = []
    nonmagnetic: list[MaterialsProjectRecord] = []
    for record in records:
        if record.ordering in MAGNETIC_ORDERING_CLASSES:
            if record.ordering == "NM":
                nonmagnetic.append(record)
            else:
                magnetic.append(record)
            continue

        if abs(record.moment_per_atom) >= magnetic_threshold:
            magnetic.append(record)
        else:
            nonmagnetic.append(record)

    if not magnetic or not nonmagnetic:
        return records

    max_nonmagnetic = max(0, int(round(max_nonmagnetic_ratio * len(magnetic))))
    if len(nonmagnetic) <= max_nonmagnetic:
        return records

    rng = random.Random(seed)
    rng.shuffle(nonmagnetic)
    balanced = magnetic + nonmagnetic[:max_nonmagnetic]
    rng.shuffle(balanced)
    return balanced


def _attach_site_moments(
    records: list[MaterialsProjectRecord],
    *,
    rester,
    chunk_size: int,
) -> list[MaterialsProjectRecord]:
    if not records:
        return records

    material_ids = [record.material_id for record in records]
    magnetism_lookup: dict[str, tuple[list[float] | None, str | None, float | None]] = {}

    for start in range(0, len(material_ids), chunk_size):
        batch_ids = material_ids[start : start + chunk_size]
        docs = rester.materials.magnetism.search(
            material_ids=batch_ids,
            chunk_size=min(chunk_size, len(batch_ids)),
            fields=["material_id", "ordering", "magmoms", "total_magnetization"],
        )
        for doc in docs:
            magnetism_lookup[str(doc.material_id)] = (
                _optional_float_list(getattr(doc, "magmoms", None)),
                normalize_ordering_label(getattr(doc, "ordering", None)),
                _optional_float(getattr(doc, "total_magnetization", None)),
            )

    enriched: list[MaterialsProjectRecord] = []
    for record in records:
        site_moments, magnetism_ordering, magnetism_total = magnetism_lookup.get(
            record.material_id,
            (None, None, None),
        )
        if site_moments is not None and len(site_moments) != record.num_sites:
            site_moments = None

        enriched.append(
            replace(
                record,
                ordering=record.ordering or magnetism_ordering,
                total_magnetization=(
                    record.total_magnetization
                    if record.total_magnetization is not None
                    else magnetism_total
                ),
                site_moments=site_moments,
            )
        )
    return enriched


def _download_file(url: str, dest: Path, *, desc: str = "") -> Path:
    """Download a file from URL if it doesn't already exist."""
    if dest.exists():
        return dest
    ensure_parent_dir(dest)
    print(f"Downloading {desc or url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _download_and_extract_jarvis(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / "jdft_3d-12-12-2022.json.zip"
    json_path = dest_dir / "jdft_3d.json"
    if json_path.exists():
        return json_path
    _download_file(_JARVIS_LATEST_ZIP_URL, archive_path, desc="JARVIS jdft_3d")
    with zipfile.ZipFile(archive_path) as zf:
        json_members = [name for name in zf.namelist() if name.lower().endswith(".json")]
        if not json_members:
            raise FileNotFoundError("JARVIS archive does not contain a JSON file.")
        member = json_members[0]
        with zf.open(member) as src, json_path.open("wb") as dst:
            dst.write(src.read())
    return json_path


def _fetch_text(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    return payload.decode("utf-8", errors="ignore")


def _mp_search_kwargs(
    *,
    min_sites: int,
    max_sites: int,
    chunk_size: int,
    num_chunks: int | None,
    fields: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "num_sites": (min_sites, max_sites),
        "chunk_size": chunk_size,
        "fields": fields,
    }
    if num_chunks is not None and num_chunks > 0:
        kwargs["num_chunks"] = num_chunks
    return kwargs


_NEMAD_GITHUB_URLS = {
    "fm_with_curie": "https://raw.githubusercontent.com/sumanitani/NEMAD-MagneticML/main/Dataset/FM_with_curie.csv",
    "afm_with_neel": "https://raw.githubusercontent.com/sumanitani/NEMAD-MagneticML/main/Dataset/AFM_with_Neel.csv",
}

_JARVIS_LATEST_ZIP_URL = "https://ndownloader.figshare.com/files/38521619"

_MAGNDATA_BASE_URL = "https://cryst.ehu.es/magndata/"

_MAGNDATA_ENTRY_URL = _MAGNDATA_BASE_URL + "index.php?index={index}"

_MAGNDATA_TEMPERATURE_RE = re.compile(
    r"Transition Temperature:\s*</b>\s*([0-9]+(?:\.[0-9]+)?)\s*K",
    flags=re.IGNORECASE,
)

_MAGNDATA_MCID_RE = re.compile(r'href="([^"]+\.mcif)"', flags=re.IGNORECASE)

_MAGNDATA_NAV_RE = re.compile(
    r'<input\s+type=hidden\s+name=index\s+value=([^ >]+)><input\s+type=submit\s+name=submit\s+value="(Previous|Next) entry"',
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class MagndataEntry:
    index: str
    temperature_k: float
    mcif_href: str
    previous_index: str | None
    next_index: str | None


def _parse_magndata_navigation(html: str) -> tuple[str | None, str | None]:
    previous_index: str | None = None
    next_index: str | None = None
    for value, direction in _MAGNDATA_NAV_RE.findall(html):
        if direction.lower().startswith("previous"):
            previous_index = value
        elif direction.lower().startswith("next"):
            next_index = value
    return previous_index, next_index


def _parse_magndata_entry(index: str, html: str) -> MagndataEntry | None:
    temp_match = _MAGNDATA_TEMPERATURE_RE.search(html)
    mcif_match = _MAGNDATA_MCID_RE.search(html)
    if temp_match is None or mcif_match is None:
        return None

    previous_index, next_index = _parse_magndata_navigation(html)

    return MagndataEntry(
        index=index,
        temperature_k=float(temp_match.group(1)),
        mcif_href=urllib.parse.urljoin(_MAGNDATA_BASE_URL, mcif_match.group(1)),
        previous_index=previous_index,
        next_index=next_index,
    )


def load_jarvis_records(
    path: str | Path,
    *,
    min_sites: int = 1,
    max_sites: int = 40,
) -> list[MaterialsProjectRecord]:
    """Load JARVIS-DFT 3D data and convert to MaterialsProjectRecord format."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        entries = json.load(f)

    records: list[MaterialsProjectRecord] = []
    skipped = 0
    for entry in tqdm(entries, desc="Loading JARVIS-DFT records", unit="material"):
        atoms = entry.get("atoms")
        if atoms is None:
            skipped += 1
            continue

        elements = atoms.get("elements", [])
        num_sites = len(elements)
        if num_sites < min_sites or num_sites > max_sites:
            continue

        try:
            structure = Structure(
                lattice=atoms["lattice_mat"],
                species=elements,
                coords=atoms["coords"],
                coords_are_cartesian=atoms.get("cartesian", False),
            )
        except Exception:
            skipped += 1
            continue

        magmom = _optional_float(entry.get("magmom_oszicar"))
        moment_per_atom = None
        if magmom is not None:
            moment_per_atom = abs(float(magmom)) / max(num_sites, 1)

        formula = entry.get("formula", structure.composition.reduced_formula)

        records.append(
            MaterialsProjectRecord(
                material_id=str(entry.get("jid", f"JARVIS-{len(records)}")),
                formula=str(formula),
                num_sites=num_sites,
                total_magnetization=_optional_float(magmom),
                moment_per_atom=moment_per_atom,
                structure=structure_as_serializable_dict(structure),
                source="jarvis_dft",
                source_id=str(entry.get("jid", "")),
                energy_above_hull=_optional_float(entry.get("ehull")),
                formation_energy_per_atom=_optional_float(entry.get("formation_energy_peratom")),
                band_gap=_optional_float(entry.get("optb88vdw_bandgap")),
                source_tags=("jarvis_dft",),
            )
        )

    print(f"Loaded {len(records)} JARVIS records ({skipped} skipped)")
    return records


def load_cif_tc_records(
    cif_dir: str | Path,
    labels_path: str | Path,
    *,
    formula_col: str = "formula",
    temperature_col: str = "value",
    type_col: str | None = "type",
    id_col: str = "material_id",
    cif_col: str | None = None,
    min_sites: int = 1,
    max_sites: int = 40,
) -> list[MaterialsProjectRecord]:
    """Load materials from CIF files with associated transition temperature labels.

    Works with the NEMAD+ICSD aligned dataset (arXiv:2602.00756) and similar
    datasets that pair CIF structures with Tc/TN values.
    """
    from pymatgen.io.cif import CifParser

    cif_dir = Path(cif_dir)
    labels_path = Path(labels_path)

    # Load labels
    if labels_path.suffix == ".csv":
        with labels_path.open(newline="", encoding="utf-8") as f:
            labels = list(csv.DictReader(f))
    else:
        with labels_path.open(encoding="utf-8") as f:
            labels = json.load(f)

    records: list[MaterialsProjectRecord] = []
    skipped = 0
    for entry in tqdm(labels, desc="Loading CIF+Tc records", unit="material"):
        mat_id = str(entry.get(id_col, f"CIF-{len(records)}"))
        formula = str(entry.get(formula_col, ""))
        temp_str = entry.get(temperature_col)
        if temp_str is None:
            continue
        try:
            temp_k = float(temp_str)
        except (ValueError, TypeError):
            continue
        temp_type = str(entry.get(type_col, "Curie")) if type_col else "Curie"

        # Find CIF file
        cif_name = entry.get(cif_col) if cif_col else None
        if cif_name is None:
            candidates = [cif_dir / f"{mat_id}.cif", cif_dir / f"{formula}.cif"]
            cif_path = next((c for c in candidates if c.exists()), None)
        else:
            cif_path = cif_dir / str(cif_name)

        if cif_path is None or not cif_path.exists():
            skipped += 1
            continue

        try:
            parser = CifParser(str(cif_path))
            structures = parser.parse_structures(primitive=True)
            if not structures:
                skipped += 1
                continue
            structure = structures[0]
        except Exception:
            skipped += 1
            continue

        num_sites = len(structure)
        if num_sites < min_sites or num_sites > max_sites:
            continue

        records.append(
            MaterialsProjectRecord(
                material_id=mat_id,
                formula=formula or structure.composition.reduced_formula,
                num_sites=num_sites,
                total_magnetization=None,
                moment_per_atom=None,
                structure=structure_as_serializable_dict(structure),
                source="cif_tc",
                source_id=mat_id,
                transition_temperature_k=temp_k,
                transition_temperature_type=temp_type,
                transition_temperature_match_strategy="direct_structure",
                transition_temperature_source="cif_tc",
                source_tags=("cif_tc",),
            )
        )

    print(f"Loaded {len(records)} CIF+Tc records ({skipped} skipped)")
    return records


def download_magndata_records(
    download_dir: str | Path,
    *,
    seed_index: str = "1.52",
    max_entries: int | None = None,
    min_sites: int = 1,
    max_sites: int = 40,
) -> list[MaterialsProjectRecord]:
    """Download and parse trusted structure-resolved Tc/TN records from MAGNDATA."""
    from pymatgen.io.cif import CifParser

    download_dir = Path(download_dir)
    pages_dir = download_dir / "pages"
    mcif_dir = download_dir / "mcif"
    pages_dir.mkdir(parents=True, exist_ok=True)
    mcif_dir.mkdir(parents=True, exist_ok=True)

    queue: deque[str] = deque([seed_index])
    queued: set[str] = {seed_index}
    seen: set[str] = set()
    records: list[MaterialsProjectRecord] = []
    skipped = 0

    while queue and (max_entries is None or len(seen) < max_entries):
        index = queue.popleft()
        seen.add(index)

        page_path = pages_dir / f"{index}.html"
        if page_path.exists():
            html = page_path.read_text(encoding="utf-8", errors="ignore")
        else:
            try:
                html = _fetch_text(_MAGNDATA_ENTRY_URL.format(index=index))
            except Exception:
                skipped += 1
                continue
            page_path.write_text(html, encoding="utf-8")

        previous_index, next_index = _parse_magndata_navigation(html)
        for neighbor in (previous_index, next_index):
            if neighbor and neighbor not in seen and neighbor not in queued:
                queue.append(neighbor)
                queued.add(neighbor)

        entry = _parse_magndata_entry(index, html)
        if entry is None:
            skipped += 1
            continue

        mcif_path = mcif_dir / f"{index}.mcif"
        try:
            _download_file(entry.mcif_href, mcif_path, desc=f"magndata {index}")
            structures = CifParser(str(mcif_path)).parse_structures(primitive=True)
        except Exception:
            skipped += 1
            continue
        if not structures:
            skipped += 1
            continue

        structure = structures[0]
        num_sites = len(structure)
        if num_sites < min_sites or num_sites > max_sites:
            continue

        raw_magmoms = structure.site_properties.get("magmom")
        site_moments: list[float] | None = None
        total_magnetization: float | None = None
        moment_per_atom: float | None = None
        ordering: str | None = None
        transition_type = "Curie"
        if raw_magmoms is not None and len(raw_magmoms) == num_sites:
            site_moments = [float(value) for value in raw_magmoms]
            total_magnetization = float(sum(site_moments))
            moment_per_atom = abs(total_magnetization) / max(num_sites, 1)
            ordering = infer_ordering_from_site_moments(site_moments)
            if ordering == "AFM":
                transition_type = "Neel"

        records.append(
            MaterialsProjectRecord(
                material_id=f"magndata-{index}",
                formula=str(structure.composition.reduced_formula),
                num_sites=num_sites,
                total_magnetization=total_magnetization,
                moment_per_atom=moment_per_atom,
                ordering=ordering,
                structure=structure_as_serializable_dict(structure),
                source="magndata",
                source_id=index,
                transition_temperature_k=entry.temperature_k,
                transition_temperature_type=transition_type,
                transition_temperature_match_strategy="direct_structure",
                transition_temperature_source="magndata",
                site_moments=site_moments,
                source_tags=("magndata",),
            )
        )

    print(
        f"Loaded {len(records)} MAGNDATA records from seed {seed_index} "
        f"({skipped} skipped, {len(seen)} pages visited)"
    )
    return records
