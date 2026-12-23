"""Curie / Neel temperature tables: parsing, formula-level hints, label cleaning.

Sources:
  Court & Cole (2018): ~5.7k Tc/TN entries (NLP-extracted from papers).
    Figshare collection: https://doi.org/10.6084/m9.figshare.c.3954418
  Updated dataset (2025): ~56k entries. doi:10.1038/s41597-025-06244-6
  NEMAD (2025): 67k magnetic materials entries. https://www.nemad.org
    Paper: Nature Communications (2025), arXiv:2409.15675
  NEMAD + ICSD aligned (2026): ~8.2k Tc + 11.3k TN with CIF structures.
    Paper: arXiv:2602.00756

Expected CSV format (auto-detected):
  formula/compound, curie_temp/neel_temp/value, [doi]
Expected JSON format:
  [{"formula": "Fe", "curie_temp": 1043.0, ...}, ...]
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from magnets.data.records import (
    MOMENT_NOISE_FLOOR,
    MaterialsProjectRecord,
    _merge_source_tags,
    _optional_str,
    normalize_formula,
)


@dataclass(frozen=True)
class TransitionTemperatureObservation:
    temperature_k: float
    temperature_type: str
    source: str
    doi: str | None = None


def _append_temperature_entry(
    lookup: dict[str, list[TransitionTemperatureObservation]],
    *,
    formula: str,
    temperature: Any,
    temperature_type: str,
    source: str,
    doi: str | None = None,
) -> None:
    if not formula:
        return
    try:
        temperature_value = float(temperature)
    except (TypeError, ValueError):
        return
    if temperature_value <= 0:
        return
    normalized_formula = normalize_formula(formula)
    if not normalized_formula:
        return
    lookup.setdefault(normalized_formula, []).append(
        TransitionTemperatureObservation(
            temperature_k=temperature_value,
            temperature_type=temperature_type,
            source=source,
            doi=doi,
        )
    )


_TC_CSV_COLUMN_NAMES = {
    "formula",
    "compound",
    "chemical_formula",
    "clean_chemical_formula",
    "normalized_composition",
    "example_formula",
    "material",
    "material_name",
    "new_column_concatenated",
}

_CURIE_VALUE_COLUMN_NAMES = {
    "curie_temp",
    "tc",
    "curie_temperature",
    "curie",
    "curie(tc)",
    "mean_tc_k",
}

_NEEL_VALUE_COLUMN_NAMES = {
    "neel_temp",
    "tn",
    "neel_temperature",
    "neel",
    "neel(tn)",
    "mean_tn_k",
}

_GENERIC_TEMPERATURE_COLUMN_NAMES = {"value", "temperature", "transition_temperature", "temperature_k"}


def _detect_columns(
    headers: list[str],
) -> tuple[str | None, str | None, list[tuple[str, str]]]:
    """Auto-detect formula, type, and temperature columns from CSV headers."""
    lower_headers = {h.lower().strip(): h for h in headers}
    formula_col = None
    for name in _TC_CSV_COLUMN_NAMES:
        if name in lower_headers:
            formula_col = lower_headers[name]
            break
    type_col = None
    for name in ("type", "temp_type", "temperature_type", "ordering_type"):
        if name in lower_headers:
            type_col = lower_headers[name]
            break
    temperature_columns: list[tuple[str, str]] = []
    for name in _CURIE_VALUE_COLUMN_NAMES:
        if name in lower_headers:
            temperature_columns.append((lower_headers[name], "Curie"))
    for name in _NEEL_VALUE_COLUMN_NAMES:
        if name in lower_headers:
            temperature_columns.append((lower_headers[name], "Neel"))
    if not temperature_columns:
        for name in _GENERIC_TEMPERATURE_COLUMN_NAMES:
            if name in lower_headers:
                temperature_columns.append((lower_headers[name], "Generic"))
                break
    return formula_col, type_col, temperature_columns


def load_curie_neel_lookup(
    *paths: str | Path,
    default_type: str | None = None,
) -> dict[str, list[TransitionTemperatureObservation]]:
    """Load Curie/Neel temperature data from CSV or JSON files.

    Returns a dict mapping normalized formula to [(temperature_k, type)].
    The *default_type* is used when the file has no type column — if ``None``,
    it is guessed from the filename (e.g. ``curie_temps.csv`` → ``"Curie"``).

    Supports Court & Cole, NEMAD exports, and similar tabular formats.
    """
    lookup: dict[str, list[TransitionTemperatureObservation]] = {}

    for raw_path in paths:
        path = Path(raw_path)
        # Guess default type from filename if not specified
        file_default = default_type
        if file_default is None:
            name_lower = path.stem.lower()
            if "neel" in name_lower or "_tn" in name_lower:
                file_default = "Neel"
            else:
                file_default = "Curie"
        file_source = path.stem.lower()

        if path.suffix == ".json":
            with path.open(encoding="utf-8") as f:
                entries = json.load(f)
            if isinstance(entries, dict):
                entries = list(entries.values())
            for entry in entries:
                formula = str(
                    entry.get("formula")
                    or entry.get("compound")
                    or entry.get("material_name")
                    or entry.get("chemical_formula", "")
                )
                entry_source = str(entry.get("source") or file_source)
                entry_doi = _optional_str(entry.get("doi") or entry.get("DOI"))
                appended = False
                for key in ("curie_temp", "tc", "curie_temperature"):
                    if entry.get(key) is not None:
                        _append_temperature_entry(
                            lookup,
                            formula=formula,
                            temperature=entry.get(key),
                            temperature_type="Curie",
                            source=entry_source,
                            doi=entry_doi,
                        )
                        appended = True
                for key in ("neel_temp", "tn", "neel_temperature"):
                    if entry.get(key) is not None:
                        _append_temperature_entry(
                            lookup,
                            formula=formula,
                            temperature=entry.get(key),
                            temperature_type="Neel",
                            source=entry_source,
                            doi=entry_doi,
                        )
                        appended = True
                if not appended:
                    _append_temperature_entry(
                        lookup,
                        formula=formula,
                        temperature=entry.get("value") or entry.get("temperature"),
                        temperature_type=str(entry.get("type", file_default)),
                        source=entry_source,
                        doi=entry_doi,
                    )

        elif path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    continue
                formula_col, type_col, temperature_columns = _detect_columns(list(reader.fieldnames))
                if formula_col is None or not temperature_columns:
                    print(f"Warning: could not detect columns in {path} (headers: {reader.fieldnames})")
                    continue
                for row in reader:
                    formula = row.get(formula_col, "").strip()
                    if not formula:
                        continue
                    row_source = str(row.get("source") or file_source)
                    row_doi = _optional_str(row.get("doi") or row.get("DOI"))
                    for temp_col, inferred_type in temperature_columns:
                        temp_str = row.get(temp_col, "").strip()
                        if not temp_str:
                            continue
                        temperature_type = inferred_type
                        if inferred_type == "Generic":
                            temperature_type = str(row.get(type_col, file_default)) if type_col else str(file_default)
                        _append_temperature_entry(
                            lookup,
                            formula=formula,
                            temperature=temp_str,
                            temperature_type=temperature_type,
                            source=row_source,
                            doi=row_doi,
                        )
        else:
            print(f"Warning: unsupported file format {path.suffix} for {path}")

    n_formulas = len(lookup)
    n_entries = sum(len(v) for v in lookup.values())
    print(f"Loaded {n_entries} Tc/TN entries for {n_formulas} unique formulas")
    return lookup


MAX_PLAUSIBLE_TC_K = 2000.0


def enrich_with_transition_temperatures(
    records: list[MaterialsProjectRecord],
    tc_lookup: dict[str, list[TransitionTemperatureObservation]],
    *,
    match_strategy: str = "formula_only",
    max_tc_k: float = MAX_PLAUSIBLE_TC_K,
) -> list[MaterialsProjectRecord]:
    """Attach formula-matched transition-temperature hints to records.

    When multiple temperature values exist for a formula, uses the median to reduce
    noise from NLP-extracted data. Values above *max_tc_k* are discarded as likely
    extraction errors (highest known bulk Tc is ~1388 K for Co alloys).
    """
    enriched = []
    matched = 0
    dropped_high = 0
    for record in records:
        if (
            record.transition_temperature_k is not None
            or record.transition_temperature_hint_k is not None
        ):
            enriched.append(record)
            continue

        key = normalize_formula(record.formula)
        observations = tc_lookup.get(key)
        if observations:
            # Filter out implausible values before taking the median
            plausible = [obs for obs in observations if obs.temperature_k <= max_tc_k]
            if not plausible:
                dropped_high += 1
                enriched.append(record)
                continue
            plausible_sorted = sorted(plausible, key=lambda obs: obs.temperature_k)
            median_idx = len(plausible_sorted) // 2
            chosen = plausible_sorted[median_idx]
            hint_source = chosen.source
            enriched.append(
                replace(
                    record,
                    transition_temperature_hint_k=chosen.temperature_k,
                    transition_temperature_hint_type=chosen.temperature_type,
                    transition_temperature_hint_match_strategy=match_strategy,
                    transition_temperature_hint_source=hint_source,
                    source_tags=_merge_source_tags(
                        record.source_tags or (record.source,),
                        (hint_source,),
                    ),
                )
            )
            matched += 1
        else:
            enriched.append(record)

    print(
        f"Enriched {matched}/{len(records)} records with transition temperatures"
        f" ({dropped_high} dropped as > {max_tc_k} K)"
    )
    return enriched


def clean_transition_temperatures(
    records: list[MaterialsProjectRecord],
    *,
    moment_threshold: float = MOMENT_NOISE_FLOOR,
) -> list[MaterialsProjectRecord]:
    """Remove formula-only transition-temperature hints that contradict DFT data.

    Strips hint Tc/TN from:
      1. Records with ordering == "NM" (DFT says non-magnetic)
      2. Records with |moment_per_atom| < threshold (effectively zero moment)

    These are likely formula-matching errors where the Tc belongs to a different
    polymorph or a different oxidation state of the same composition.
    """
    cleaned = []
    dropped_nm = 0
    dropped_low_moment = 0

    for record in records:
        if record.transition_temperature_hint_k is None:
            cleaned.append(record)
            continue

        # Rule 1: NM ordering contradicts having a Curie/Neel temperature
        if record.ordering == "NM":
            cleaned.append(
                replace(
                    record,
                    transition_temperature_hint_k=None,
                    transition_temperature_hint_type=None,
                    transition_temperature_hint_match_strategy=None,
                    transition_temperature_hint_source=None,
                )
            )
            dropped_nm += 1
            continue

        # Rule 2: negligible moment contradicts magnetic transition
        if (
            record.moment_per_atom is not None
            and abs(record.moment_per_atom) < moment_threshold
        ):
            cleaned.append(
                replace(
                    record,
                    transition_temperature_hint_k=None,
                    transition_temperature_hint_type=None,
                    transition_temperature_hint_match_strategy=None,
                    transition_temperature_hint_source=None,
                )
            )
            dropped_low_moment += 1
            continue

        cleaned.append(record)

    total_dropped = dropped_nm + dropped_low_moment
    print(
        f"Tc cleanup: removed {total_dropped} contradictory labels "
        f"({dropped_nm} NM ordering, {dropped_low_moment} low moment < {moment_threshold} μ_B/atom)"
    )
    return cleaned
