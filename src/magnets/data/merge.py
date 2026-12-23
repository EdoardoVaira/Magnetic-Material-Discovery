"""Structure-aware deduplication and merging of records across sources."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from pymatgen.analysis.structure_matcher import StructureMatcher

from magnets.data.records import (
    MAGNETIC_ORDERING_CLASSES,
    MOMENT_NOISE_FLOOR,
    MaterialsProjectRecord,
    _merge_source_tags,
    _optional_float,
    normalize_formula,
)


def _record_bucket_key(record: "MaterialsProjectRecord") -> tuple[str, int]:
    return normalize_formula(record.formula), int(record.num_sites)


_MERGE_VOLUME_BIN_WIDTH = 0.5

_MERGE_RATIO_BIN_WIDTH = 0.1


def _record_bucket_signature(record: "MaterialsProjectRecord") -> tuple[str, int, int, int, int]:
    formula, num_sites = _record_bucket_key(record)
    lattice = record.structure.get("lattice", {})
    lengths = sorted(
        [
            max(_optional_float(lattice.get("a")) or 0.0, 1e-6),
            max(_optional_float(lattice.get("b")) or 0.0, 1e-6),
            max(_optional_float(lattice.get("c")) or 0.0, 1e-6),
        ]
    )
    volume = max(_optional_float(lattice.get("volume")) or 0.0, 0.0)
    volume_per_atom = volume / max(num_sites, 1)
    ratio_b = lengths[1] / lengths[0]
    ratio_c = lengths[2] / lengths[0]
    return (
        formula,
        num_sites,
        int(round(volume_per_atom / _MERGE_VOLUME_BIN_WIDTH)),
        int(round(ratio_b / _MERGE_RATIO_BIN_WIDTH)),
        int(round(ratio_c / _MERGE_RATIO_BIN_WIDTH)),
    )


def _record_bucket_search_keys(record: "MaterialsProjectRecord") -> list[tuple[str, int, int, int, int]]:
    formula, num_sites, volume_bin, ratio_b_bin, ratio_c_bin = _record_bucket_signature(record)
    keys: list[tuple[str, int, int, int, int]] = [
        (formula, num_sites, volume_bin, ratio_b_bin, ratio_c_bin)
    ]
    for delta_volume in (-2, -1, 0, 1, 2):
        for delta_ratio_b in (-1, 0, 1):
            for delta_ratio_c in (-1, 0, 1):
                candidate = (
                    formula,
                    num_sites,
                    volume_bin + delta_volume,
                    ratio_b_bin + delta_ratio_b,
                    ratio_c_bin + delta_ratio_c,
                )
                if candidate not in keys:
                    keys.append(candidate)
    return keys


def _records_match_by_structure(
    left: "MaterialsProjectRecord",
    right: "MaterialsProjectRecord",
    *,
    matcher: StructureMatcher,
) -> bool:
    if left.source == right.source and left.source_id and right.source_id:
        return left.source_id == right.source_id
    if left.num_sites != right.num_sites:
        return False
    if normalize_formula(left.formula) != normalize_formula(right.formula):
        return False
    try:
        return bool(matcher.fit(left.to_structure(), right.to_structure()))
    except Exception:
        return False


def _merge_record_fields(
    existing: "MaterialsProjectRecord",
    incoming: "MaterialsProjectRecord",
    *,
    transition_temperature_match_strategy: str | None = None,
) -> "MaterialsProjectRecord":
    updated = replace(
        existing,
        total_magnetization=(
            existing.total_magnetization
            if existing.total_magnetization is not None
            else incoming.total_magnetization
        ),
        moment_per_atom=(
            existing.moment_per_atom
            if existing.moment_per_atom is not None
            else incoming.moment_per_atom
        ),
        ordering=existing.ordering if existing.ordering is not None else incoming.ordering,
        energy_above_hull=(
            existing.energy_above_hull
            if existing.energy_above_hull is not None
            else incoming.energy_above_hull
        ),
        formation_energy_per_atom=(
            existing.formation_energy_per_atom
            if existing.formation_energy_per_atom is not None
            else incoming.formation_energy_per_atom
        ),
        band_gap=existing.band_gap if existing.band_gap is not None else incoming.band_gap,
        transition_temperature_k=(
            existing.transition_temperature_k
            if existing.transition_temperature_k is not None
            else incoming.transition_temperature_k
        ),
        transition_temperature_type=(
            existing.transition_temperature_type
            if existing.transition_temperature_type is not None
            else incoming.transition_temperature_type
        ),
        transition_temperature_match_strategy=(
            existing.transition_temperature_match_strategy
            if existing.transition_temperature_match_strategy is not None
            else transition_temperature_match_strategy
            or incoming.transition_temperature_match_strategy
        ),
        transition_temperature_source=(
            existing.transition_temperature_source
            if existing.transition_temperature_source is not None
            else incoming.transition_temperature_source
        ),
        transition_temperature_hint_k=(
            existing.transition_temperature_hint_k
            if existing.transition_temperature_hint_k is not None
            else incoming.transition_temperature_hint_k
        ),
        transition_temperature_hint_type=(
            existing.transition_temperature_hint_type
            if existing.transition_temperature_hint_type is not None
            else incoming.transition_temperature_hint_type
        ),
        transition_temperature_hint_match_strategy=(
            existing.transition_temperature_hint_match_strategy
            if existing.transition_temperature_hint_match_strategy is not None
            else incoming.transition_temperature_hint_match_strategy
        ),
        transition_temperature_hint_source=(
            existing.transition_temperature_hint_source
            if existing.transition_temperature_hint_source is not None
            else incoming.transition_temperature_hint_source
        ),
        is_stable=existing.is_stable if existing.is_stable is not None else incoming.is_stable,
        is_theoretical=(
            existing.is_theoretical
            if existing.is_theoretical is not None
            else incoming.is_theoretical
        ),
        site_moments=(
            existing.site_moments
            if existing.site_moments is not None
            else incoming.site_moments
        ),
        source_tags=_merge_source_tags(
            existing.source_tags or (existing.source,),
            incoming.source_tags or (incoming.source,),
        ),
    )
    return updated


def _record_exact_structure_hash(record: MaterialsProjectRecord) -> str:
    payload = json.dumps(record.structure, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _record_supervision_count(record: MaterialsProjectRecord) -> int:
    return sum(
        int(flag)
        for flag in (
            record.energy_above_hull is not None,
            record.formation_energy_per_atom is not None,
            record.band_gap is not None,
            record.moment_per_atom is not None,
            record.ordering in MAGNETIC_ORDERING_CLASSES,
            record.transition_temperature_k is not None,
            record.transition_temperature_hint_k is not None,
            record.site_moments is not None and len(record.site_moments) == record.num_sites,
        )
    )


def _record_priority_key(record: MaterialsProjectRecord) -> tuple[int, int, str]:
    source_priority = {
        "materials_project": 3,
        "magndata": 2,
        "cif_tc": 2,
        "jarvis_dft": 1,
    }.get(record.source, 0)
    return (
        _record_supervision_count(record),
        source_priority,
        str(record.material_id),
    )


def finalize_records(
    records: list[MaterialsProjectRecord],
    *,
    moment_threshold: float = MOMENT_NOISE_FLOOR,
) -> list[MaterialsProjectRecord]:
    """Final dataset cleanup before writing.

    This step:
      1. Normalizes the small MAGNDATA sign inconsistency where
         `moment_per_atom = abs(total_magnetization) / nsites` but
         `total_magnetization` can still be negative.
      2. Drops trusted Tc/TN labels that are internally contradictory with the
         same row's magnetic ordering.
      3. Deduplicates exact repeated structures that can survive the source
         merge, especially duplicate MP material IDs pointing to the same
         crystal.
    """

    sanitized: list[MaterialsProjectRecord] = []
    fixed_moment_sign = 0
    dropped_trusted_tc_nm = 0
    dropped_trusted_tc_type_conflict = 0

    for record in records:
        updated = record

        if (
            updated.total_magnetization is not None
            and updated.moment_per_atom is not None
            and updated.num_sites > 0
        ):
            signed = updated.total_magnetization / updated.num_sites
            magnitude = abs(updated.total_magnetization) / updated.num_sites
            if (
                abs(updated.moment_per_atom - magnitude) <= 1e-8
                and abs(updated.moment_per_atom - signed) > 1e-8
            ):
                updated = replace(updated, total_magnetization=abs(updated.total_magnetization))
                fixed_moment_sign += 1

        if updated.transition_temperature_k is not None:
            tc_conflicts_nm = updated.ordering == "NM"
            tc_conflicts_type = (
                (updated.transition_temperature_type == "Neel" and updated.ordering == "FM")
                or (updated.transition_temperature_type == "Curie" and updated.ordering == "AFM")
            )
            if tc_conflicts_nm or tc_conflicts_type:
                updated = replace(
                    updated,
                    transition_temperature_k=None,
                    transition_temperature_type=None,
                    transition_temperature_match_strategy=None,
                    transition_temperature_source=None,
                )
                if tc_conflicts_nm:
                    dropped_trusted_tc_nm += 1
                if tc_conflicts_type:
                    dropped_trusted_tc_type_conflict += 1

        sanitized.append(updated)

    deduped: list[MaterialsProjectRecord] = []
    exact_index: dict[str, int] = {}
    collapsed_duplicates = 0
    for record in sanitized:
        key = _record_exact_structure_hash(record)
        existing_idx = exact_index.get(key)
        if existing_idx is None:
            exact_index[key] = len(deduped)
            deduped.append(record)
            continue

        existing = deduped[existing_idx]
        preferred, other = (
            (record, existing)
            if _record_priority_key(record) > _record_priority_key(existing)
            else (existing, record)
        )
        transition_strategy = preferred.transition_temperature_match_strategy
        if (
            transition_strategy is None
            and other.transition_temperature_k is not None
            and other.transition_temperature_match_strategy == "direct_structure"
        ):
            transition_strategy = "structure_match"
        merged = _merge_record_fields(
            preferred,
            other,
            transition_temperature_match_strategy=transition_strategy,
        )
        deduped[existing_idx] = merged
        collapsed_duplicates += 1

    print(
        "Final cleanup: "
        f"fixed {fixed_moment_sign} signed-moment rows, "
        f"dropped {dropped_trusted_tc_nm} trusted Tc rows with NM ordering, "
        f"dropped {dropped_trusted_tc_type_conflict} trusted Tc rows with Tc/TN-type conflicts, "
        f"collapsed {collapsed_duplicates} exact duplicate structures"
    )
    return deduped


def merge_records(
    primary: list[MaterialsProjectRecord],
    *secondary_sources: list[MaterialsProjectRecord],
    structure_match: bool = True,
) -> list[MaterialsProjectRecord]:
    """Merge records from multiple sources, primary taking precedence.

    Records are matched by structure, not just formula. Formula-only matching is
    too noisy for polymorph-sensitive labels like hull, band gap, ordering, and
    transition temperature.
    """
    matcher = StructureMatcher(
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
        ltol=0.1,
        stol=0.1,
        angle_tol=2.0,
    )
    bucket_index: dict[tuple[str, int, int, int, int], list[int]] = {}
    merged = list(primary)
    for i, record in enumerate(merged):
        bucket_index.setdefault(_record_bucket_signature(record), []).append(i)

    added = 0
    enriched = 0
    for source_records in secondary_sources:
        for record in source_records:
            candidate_indices: list[int] = []
            seen_indices: set[int] = set()
            for key in _record_bucket_search_keys(record):
                for idx in bucket_index.get(key, []):
                    if idx not in seen_indices:
                        seen_indices.add(idx)
                        candidate_indices.append(idx)
            match_idx: int | None = None
            for idx in candidate_indices:
                existing = merged[idx]
                if not structure_match or _records_match_by_structure(
                    existing,
                    record,
                    matcher=matcher,
                ):
                    match_idx = idx
                    break

            if match_idx is None:
                bucket_index.setdefault(_record_bucket_signature(record), []).append(len(merged))
                merged.append(record)
                added += 1
                continue

            existing = merged[match_idx]
            transition_strategy = existing.transition_temperature_match_strategy
            if (
                transition_strategy is None
                and record.transition_temperature_k is not None
                and record.transition_temperature_match_strategy == "direct_structure"
            ):
                transition_strategy = "structure_match"
            updated = _merge_record_fields(
                existing,
                record,
                transition_temperature_match_strategy=transition_strategy,
            )
            if updated != existing:
                merged[match_idx] = updated
                enriched += 1

    print(
        f"Merge: {len(primary)} primary + {added} new materials, "
        f"{enriched} enriched with missing fields = {len(merged)} total"
    )
    return merged
