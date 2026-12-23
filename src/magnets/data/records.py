"""The unified material record: schema, normalization, JSONL I/O, summary stats."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pymatgen.core import Composition, Structure

from magnets.utils import ensure_parent_dir

BASE_SUMMARY_FIELDS = [
    "material_id",
    "formula_pretty",
    "nsites",
    "structure",
]

MOMENT_SUMMARY_FIELDS = [
    *BASE_SUMMARY_FIELDS,
    "total_magnetization",
]

BENCHMARK_SUMMARY_FIELDS = [
    *BASE_SUMMARY_FIELDS,
    "total_magnetization",
    "ordering",
    "energy_above_hull",
    "formation_energy_per_atom",
    "band_gap",
    "is_stable",
    "theoretical",
]

MAGNETIC_ORDERING_CLASSES = ("NM", "FM", "FiM", "AFM")

UNKNOWN_ORDERING = "Unknown"


@dataclass(frozen=True)
class MaterialsProjectRecord:
    material_id: str
    formula: str
    num_sites: int
    total_magnetization: float | None
    moment_per_atom: float | None
    structure: dict[str, Any]
    source: str = "materials_project"
    source_id: str | None = None
    ordering: str | None = None
    energy_above_hull: float | None = None
    formation_energy_per_atom: float | None = None
    band_gap: float | None = None
    transition_temperature_k: float | None = None
    transition_temperature_type: str | None = None
    transition_temperature_match_strategy: str | None = None
    transition_temperature_source: str | None = None
    transition_temperature_hint_k: float | None = None
    transition_temperature_hint_type: str | None = None
    transition_temperature_hint_match_strategy: str | None = None
    transition_temperature_hint_source: str | None = None
    is_stable: bool | None = None
    is_theoretical: bool | None = None
    site_moments: list[float] | None = None
    source_tags: tuple[str, ...] = ()

    @classmethod
    def from_summary_doc(cls, doc: Any) -> MaterialsProjectRecord:
        structure = getattr(doc, "structure", None)
        total_magnetization = getattr(doc, "total_magnetization", None)
        num_sites = getattr(doc, "nsites", None)

        if structure is None:
            raise ValueError("Missing structure.")
        if total_magnetization is None:
            raise ValueError("Missing total_magnetization.")
        if num_sites is None:
            raise ValueError("Missing nsites.")

        formula = getattr(doc, "formula_pretty", None) or "unknown"
        return cls(
            material_id=str(getattr(doc, "material_id")),
            formula=str(formula),
            num_sites=int(num_sites),
            total_magnetization=float(total_magnetization),
            moment_per_atom=float(total_magnetization) / float(num_sites),
            structure=structure_as_serializable_dict(structure),
            source="materials_project",
            source_id=str(getattr(doc, "material_id")),
            ordering=normalize_ordering_label(getattr(doc, "ordering", None)),
            energy_above_hull=_optional_float(getattr(doc, "energy_above_hull", None)),
            formation_energy_per_atom=_optional_float(getattr(doc, "formation_energy_per_atom", None)),
            band_gap=_optional_float(getattr(doc, "band_gap", None)),
            transition_temperature_match_strategy=None,
            transition_temperature_source=None,
            is_stable=_optional_bool(getattr(doc, "is_stable", None)),
            is_theoretical=_optional_bool(getattr(doc, "theoretical", None)),
            site_moments=None,
            source_tags=("materials_project",),
        )

    @classmethod
    def from_summary_doc_partial(cls, doc: Any) -> MaterialsProjectRecord:
        structure = getattr(doc, "structure", None)
        num_sites = getattr(doc, "nsites", None)

        if structure is None:
            raise ValueError("Missing structure.")
        if num_sites is None:
            raise ValueError("Missing nsites.")

        total_magnetization = _optional_float(getattr(doc, "total_magnetization", None))
        formula = getattr(doc, "formula_pretty", None) or "unknown"
        return cls(
            material_id=str(getattr(doc, "material_id")),
            formula=str(formula),
            num_sites=int(num_sites),
            total_magnetization=total_magnetization,
            moment_per_atom=(
                None
                if total_magnetization is None
                else float(total_magnetization) / float(num_sites)
            ),
            structure=structure_as_serializable_dict(structure),
            source="materials_project",
            source_id=str(getattr(doc, "material_id")),
            ordering=normalize_ordering_label(getattr(doc, "ordering", None)),
            energy_above_hull=_optional_float(getattr(doc, "energy_above_hull", None)),
            formation_energy_per_atom=_optional_float(getattr(doc, "formation_energy_per_atom", None)),
            band_gap=_optional_float(getattr(doc, "band_gap", None)),
            transition_temperature_match_strategy=None,
            transition_temperature_source=None,
            is_stable=_optional_bool(getattr(doc, "is_stable", None)),
            is_theoretical=_optional_bool(getattr(doc, "theoretical", None)),
            site_moments=None,
            source_tags=("materials_project",),
        )

    @classmethod
    def from_json(cls, line: str) -> MaterialsProjectRecord:
        payload = json.loads(line)
        return cls(
            material_id=str(payload["material_id"]),
            formula=str(payload["formula"]),
            num_sites=int(payload["num_sites"]),
            total_magnetization=_optional_float(payload.get("total_magnetization")),
            moment_per_atom=_optional_float(payload.get("moment_per_atom")),
            structure=payload["structure"],
            source=str(payload.get("source", "materials_project")),
            source_id=_optional_str(payload.get("source_id")),
            ordering=normalize_ordering_label(payload.get("ordering")),
            energy_above_hull=_optional_float(payload.get("energy_above_hull")),
            formation_energy_per_atom=_optional_float(payload.get("formation_energy_per_atom")),
            band_gap=_optional_float(payload.get("band_gap")),
            transition_temperature_k=_optional_float(payload.get("transition_temperature_k")),
            transition_temperature_type=_optional_str(payload.get("transition_temperature_type")),
            transition_temperature_match_strategy=_optional_str(
                payload.get("transition_temperature_match_strategy")
            ),
            transition_temperature_source=_optional_str(payload.get("transition_temperature_source")),
            transition_temperature_hint_k=_optional_float(payload.get("transition_temperature_hint_k")),
            transition_temperature_hint_type=_optional_str(payload.get("transition_temperature_hint_type")),
            transition_temperature_hint_match_strategy=_optional_str(
                payload.get("transition_temperature_hint_match_strategy")
            ),
            transition_temperature_hint_source=_optional_str(
                payload.get("transition_temperature_hint_source")
            ),
            is_stable=_optional_bool(payload.get("is_stable")),
            is_theoretical=_optional_bool(payload.get("is_theoretical")),
            site_moments=_optional_float_list(payload.get("site_moments")),
            source_tags=tuple(
                payload.get("source_tags")
                or [str(payload.get("source", "materials_project"))]
            ),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def to_structure(self) -> Structure:
        return Structure.from_dict(self.structure)

    @property
    def has_any_label(self) -> bool:
        return any(
            (
                self.energy_above_hull is not None,
                self.formation_energy_per_atom is not None,
                self.band_gap is not None,
                self.moment_per_atom is not None,
                self.ordering in MAGNETIC_ORDERING_CLASSES,
                self.transition_temperature_k is not None,
                self.site_moments is not None and len(self.site_moments) == self.num_sites,
            )
        )


@dataclass(frozen=True)
class DatasetSummary:
    num_materials: int
    mean_sites: float
    min_sites: int
    max_sites: int
    mean_abs_moment_per_atom: float | None
    mean_abs_total_magnetization: float | None
    formation_energy_coverage: float | None
    band_gap_coverage: float | None
    site_moment_coverage: float | None
    transition_temperature_coverage: float | None
    transition_temperature_hint_coverage: float | None
    ordering_counts: dict[str, int]
    source_counts: dict[str, int]
    transition_temperature_match_counts: dict[str, int]
    transition_temperature_hint_match_counts: dict[str, int]
    stable_fraction: float | None
    theoretical_fraction: float | None
    mean_energy_above_hull: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize_materials_dataset(
    records: list[MaterialsProjectRecord],
) -> DatasetSummary:
    if not records:
        raise ValueError("Need at least one record to summarize the dataset.")

    num_sites = [record.num_sites for record in records]
    orderings = Counter(
        record.ordering
        for record in records
        if getattr(record, "ordering", None) is not None
    )
    source_counts = Counter(record.source for record in records)
    transition_temperature_match_counts = Counter(
        record.transition_temperature_match_strategy
        for record in records
        if getattr(record, "transition_temperature_match_strategy", None) is not None
    )
    transition_temperature_hint_match_counts = Counter(
        record.transition_temperature_hint_match_strategy
        for record in records
        if getattr(record, "transition_temperature_hint_match_strategy", None) is not None
    )
    energy_above_hull = [
        record.energy_above_hull
        for record in records
        if getattr(record, "energy_above_hull", None) is not None
    ]
    stable_flags = [
        record.is_stable
        for record in records
        if getattr(record, "is_stable", None) is not None
    ]
    theoretical_flags = [
        record.is_theoretical
        for record in records
        if getattr(record, "is_theoretical", None) is not None
    ]
    moment_per_atom = [
        record.moment_per_atom
        for record in records
        if getattr(record, "moment_per_atom", None) is not None
    ]
    total_magnetization = [
        record.total_magnetization
        for record in records
        if getattr(record, "total_magnetization", None) is not None
    ]
    formation_energy_flags = [
        1 for record in records if getattr(record, "formation_energy_per_atom", None) is not None
    ]
    band_gap_flags = [
        1 for record in records if getattr(record, "band_gap", None) is not None
    ]
    site_moment_flags = [
        1
        for record in records
        if (
            getattr(record, "site_moments", None) is not None
            and len(getattr(record, "site_moments")) == record.num_sites
        )
    ]
    transition_temperature_flags = [
        1 for record in records if getattr(record, "transition_temperature_k", None) is not None
    ]
    transition_temperature_hint_flags = [
        1 for record in records if getattr(record, "transition_temperature_hint_k", None) is not None
    ]

    return DatasetSummary(
        num_materials=len(records),
        mean_sites=sum(num_sites) / len(num_sites),
        min_sites=min(num_sites),
        max_sites=max(num_sites),
        mean_abs_moment_per_atom=(
            sum(abs(value) for value in moment_per_atom) / len(moment_per_atom)
            if moment_per_atom
            else None
        ),
        mean_abs_total_magnetization=(
            sum(abs(value) for value in total_magnetization) / len(total_magnetization)
            if total_magnetization
            else None
        ),
        formation_energy_coverage=(sum(formation_energy_flags) / len(records) if records else None),
        band_gap_coverage=(sum(band_gap_flags) / len(records) if records else None),
        site_moment_coverage=(sum(site_moment_flags) / len(records) if records else None),
        transition_temperature_coverage=(
            sum(transition_temperature_flags) / len(records) if records else None
        ),
        transition_temperature_hint_coverage=(
            sum(transition_temperature_hint_flags) / len(records) if records else None
        ),
        ordering_counts=dict(sorted(orderings.items())),
        source_counts=dict(sorted(source_counts.items())),
        transition_temperature_match_counts=dict(sorted(transition_temperature_match_counts.items())),
        transition_temperature_hint_match_counts=dict(
            sorted(transition_temperature_hint_match_counts.items())
        ),
        stable_fraction=(
            sum(1 for flag in stable_flags if flag) / len(stable_flags)
            if stable_flags
            else None
        ),
        theoretical_fraction=(
            sum(1 for flag in theoretical_flags if flag) / len(theoretical_flags)
            if theoretical_flags
            else None
        ),
        mean_energy_above_hull=(
            sum(energy_above_hull) / len(energy_above_hull)
            if energy_above_hull
            else None
        ),
    )


def normalize_ordering_label(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "value"):
        value = value.value
    return str(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    return [float(item) for item in value]


def normalize_formula(formula: str) -> str:
    """Normalize a chemical formula for cross-database matching."""
    try:
        return Composition(formula).reduced_formula
    except Exception:
        return formula.strip()


def infer_ordering_from_site_moments(
    site_moments: list[float],
    *,
    magnetic_threshold: float = 0.1,
    compensation_threshold: float = 0.1,
) -> str:
    if not site_moments:
        return "NM"
    magnitudes = [abs(float(value)) for value in site_moments]
    if max(magnitudes, default=0.0) < magnetic_threshold:
        return "NM"
    signed_sum = float(sum(float(value) for value in site_moments))
    abs_sum = float(sum(magnitudes))
    if abs_sum <= 1e-8:
        return "NM"
    pos = any(float(value) >= magnetic_threshold for value in site_moments)
    neg = any(float(value) <= -magnetic_threshold for value in site_moments)
    if pos and neg:
        if abs(signed_sum) <= compensation_threshold * abs_sum:
            return "AFM"
        return "FiM"
    return "FM"


def structure_as_serializable_dict(structure: Structure) -> dict[str, Any]:
    payload = structure.as_dict()
    raw_magmoms = list(structure.site_properties.get("magmom", []))
    for idx, site in enumerate(payload.get("sites", [])):
        props = site.get("properties")
        if not props:
            continue
        cleaned: dict[str, Any] = {}
        for key, value in props.items():
            if key == "magmom":
                source_value = raw_magmoms[idx] if idx < len(raw_magmoms) else value
                try:
                    cleaned[key] = float(source_value)
                except Exception:
                    cleaned[key] = str(source_value)
                continue
            try:
                json.dumps(value)
                cleaned[key] = value
            except TypeError:
                cleaned[key] = str(value)
        site["properties"] = cleaned
    return payload


def _merge_source_tags(
    existing: tuple[str, ...],
    incoming: tuple[str, ...],
) -> tuple[str, ...]:
    merged: list[str] = []
    for tag in (*existing, *incoming):
        if tag and tag not in merged:
            merged.append(tag)
    return tuple(merged)


MOMENT_NOISE_FLOOR = 0.01  # μ_B/atom — below this, magnetism is numerical noise


def write_records(
    path: str | Path,
    records: list[MaterialsProjectRecord],
) -> None:
    output_path = Path(path)
    ensure_parent_dir(output_path)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.to_json())
            handle.write("\n")


def load_records(path: str | Path) -> list[MaterialsProjectRecord]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as handle:
        return [MaterialsProjectRecord.from_json(line) for line in handle if line.strip()]
