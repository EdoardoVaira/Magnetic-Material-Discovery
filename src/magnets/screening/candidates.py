"""Screening config, prediction record, ranking scores and shortlists."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from pymatgen.core import Composition

from magnets.data.records import MAGNETIC_ORDERING_CLASSES

RARE_EARTH_ELEMENTS: frozenset[str] = frozenset(
    {
        "Sc", "Y",
        "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    }
)

RADIOACTIVE_ELEMENTS: frozenset[str] = frozenset(
    {"Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf"}
)

TOXICITY_FLAG_ELEMENTS: frozenset[str] = frozenset({"Hg", "Cd", "Pb"})

NOBLE_METAL_ELEMENTS: frozenset[str] = frozenset({"Ru", "Rh", "Pd", "Os", "Ir", "Pt", "Au"})


@dataclass(frozen=True)
class GNoMEScreeningConfig:
    summary_csv: Path
    cif_zip: Path
    run_dir: Path
    output_dir: Path
    required_elements: tuple[str, ...] = ("Fe", "Co", "Ni", "Mn", "Cr")
    allowed_elements: tuple[str, ...] = ()
    max_sites: int = 12
    max_elements: int = 4
    max_candidates: int | None = None
    shard_index: int = 0
    num_shards: int = 1
    batch_size: int = 64
    device: str = "auto"
    top_k: int = 100
    report_examples: int = 12
    stability_reference: float = 0.1


@dataclass(frozen=True)
class GNoMEPrediction:
    material_id: str
    formula: str
    composition: str
    elements: tuple[str, ...]
    num_sites: int
    crystal_system: str
    space_group: str
    predicted_energy_above_hull: float
    predicted_formation_energy_per_atom: float
    predicted_band_gap: float
    predicted_moment_per_atom: float
    predicted_transition_temperature: float | None
    predicted_site_moments: tuple[float, ...]
    predicted_site_moment_mean: float
    predicted_site_moment_abs_mean: float
    predicted_ordering: str
    ordering_probs: dict[str, float]
    score: float
    predicted_moment_from_sites: float | None = None
    predicted_is_magnetic_probability: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _contains_any(elements: tuple[str, ...], blocked: frozenset[str]) -> bool:
    return any(element in blocked for element in elements)


def _is_rare_earth_free(prediction: GNoMEPrediction) -> bool:
    return not _contains_any(prediction.elements, RARE_EARTH_ELEMENTS)


def _average_atomic_mass_per_atom(prediction: GNoMEPrediction) -> float:
    composition = Composition(prediction.composition)
    return float(composition.weight / composition.num_atoms)


def _promising_score(prediction: GNoMEPrediction) -> float:
    fm_like = (
        prediction.ordering_probs.get("FM", 0.0)
        + 0.9 * prediction.ordering_probs.get("FiM", 0.0)
        + 0.2 * prediction.ordering_probs.get("AFM", 0.0)
    )
    stability = max(0.0, 1.0 - max(prediction.predicted_energy_above_hull, 0.0) / 0.05)
    moment = min(max(prediction.predicted_moment_per_atom, 0.0) / 2.5, 1.5)
    transition = prediction.predicted_transition_temperature
    transition_factor = 0.55 if transition is None else min(max(transition, 0.0) / 400.0, 1.5)
    metallicity = 1.0 / (1.0 + max(prediction.predicted_band_gap, 0.0))
    practicality = 1.0
    if _contains_any(prediction.elements, RADIOACTIVE_ELEMENTS):
        practicality *= 0.15
    if _contains_any(prediction.elements, TOXICITY_FLAG_ELEMENTS):
        practicality *= 0.7
    if _contains_any(prediction.elements, RARE_EARTH_ELEMENTS):
        practicality *= 0.78
    if len(prediction.elements) > 4:
        practicality *= 0.93
    if prediction.num_sites > 20:
        practicality *= 0.92

    return float(moment * (0.2 + 0.8 * fm_like) * stability * (0.75 + 0.25 * metallicity) * transition_factor * practicality)


def _lightweight_score(prediction: GNoMEPrediction) -> float:
    avg_mass = _average_atomic_mass_per_atom(prediction)
    mass_factor = min(2.0, 50.0 / max(avg_mass, 1e-6))
    return float(_promising_score(prediction) * mass_factor)


def _low_cost_score(prediction: GNoMEPrediction) -> float:
    affordability = 1.0
    if _contains_any(prediction.elements, RADIOACTIVE_ELEMENTS):
        affordability *= 0.05
    if _contains_any(prediction.elements, TOXICITY_FLAG_ELEMENTS):
        affordability *= 0.55
    if _contains_any(prediction.elements, RARE_EARTH_ELEMENTS):
        affordability *= 0.45
    if _contains_any(prediction.elements, NOBLE_METAL_ELEMENTS):
        affordability *= 0.4
    avg_mass = _average_atomic_mass_per_atom(prediction)
    affordability *= min(1.6, 55.0 / max(avg_mass, 1e-6))
    if len(prediction.elements) > 4:
        affordability *= 0.93
    if prediction.num_sites > 20:
        affordability *= 0.95
    return float(_promising_score(prediction) * affordability)


def _candidate_row(rank: int, prediction: GNoMEPrediction) -> dict[str, object]:
    return {
        "rank": rank,
        "material_id": prediction.material_id,
        "formula": prediction.formula,
        "num_sites": prediction.num_sites,
        "elements": ",".join(prediction.elements),
        "crystal_system": prediction.crystal_system,
        "space_group": prediction.space_group,
        "rare_earth_free": _is_rare_earth_free(prediction),
        "average_atomic_mass_per_atom": round(_average_atomic_mass_per_atom(prediction), 6),
        "predicted_energy_above_hull": round(prediction.predicted_energy_above_hull, 6),
        "predicted_formation_energy_per_atom": round(prediction.predicted_formation_energy_per_atom, 6),
        "predicted_band_gap": round(prediction.predicted_band_gap, 6),
        "predicted_moment_per_atom": round(prediction.predicted_moment_per_atom, 6),
        "predicted_transition_temperature": (
            None
            if prediction.predicted_transition_temperature is None
            else round(prediction.predicted_transition_temperature, 6)
        ),
        "predicted_moment_from_sites": (
            None
            if prediction.predicted_moment_from_sites is None
            else round(prediction.predicted_moment_from_sites, 6)
        ),
        "predicted_site_moment_mean": round(prediction.predicted_site_moment_mean, 6),
        "predicted_site_moment_abs_mean": round(prediction.predicted_site_moment_abs_mean, 6),
        "predicted_is_magnetic_probability": (
            None
            if prediction.predicted_is_magnetic_probability is None
            else round(prediction.predicted_is_magnetic_probability, 6)
        ),
        "predicted_ordering": prediction.predicted_ordering,
        "score": round(prediction.score, 6),
        "promising_score": round(_promising_score(prediction), 6),
        "lightweight_score": round(_lightweight_score(prediction), 6),
        "low_cost_score": round(_low_cost_score(prediction), 6),
        **{f"p_{label}": round(prediction.ordering_probs[label], 6) for label in MAGNETIC_ORDERING_CLASSES},
    }


def _write_prediction_csv(path: Path, predictions: list[GNoMEPrediction]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rank",
                "material_id",
                "formula",
                "num_sites",
                "elements",
                "crystal_system",
                "space_group",
                "rare_earth_free",
                "average_atomic_mass_per_atom",
                "predicted_energy_above_hull",
                "predicted_formation_energy_per_atom",
                "predicted_band_gap",
                "predicted_moment_per_atom",
                "predicted_transition_temperature",
                "predicted_moment_from_sites",
                "predicted_site_moment_mean",
                "predicted_site_moment_abs_mean",
                "predicted_is_magnetic_probability",
                "predicted_ordering",
                "score",
                "promising_score",
                "lightweight_score",
                "low_cost_score",
                *[f"p_{label}" for label in MAGNETIC_ORDERING_CLASSES],
            ],
        )
        writer.writeheader()
        for rank, prediction in enumerate(predictions, start=1):
            writer.writerow(_candidate_row(rank, prediction))


def _build_shortlists(
    predictions: list[GNoMEPrediction],
    *,
    shortlist_size: int = 30,
) -> dict[str, list[GNoMEPrediction]]:
    overall = predictions[:shortlist_size]
    no_rare_earth = [item for item in predictions if _is_rare_earth_free(item)][:shortlist_size]
    practical_pool = sorted(predictions, key=lambda item: (_promising_score(item), item.score), reverse=True)
    lightweight_pool = sorted(predictions, key=lambda item: (_lightweight_score(item), _promising_score(item), item.score), reverse=True)
    low_cost_pool = sorted(predictions, key=lambda item: (_low_cost_score(item), _promising_score(item), item.score), reverse=True)
    promising = practical_pool[:shortlist_size]
    return {
        "overall_top30": overall,
        "rare_earth_free_top30": no_rare_earth,
        "most_promising_top30": promising,
        "lightweight_top30": lightweight_pool[:shortlist_size],
        "low_cost_top30": low_cost_pool[:shortlist_size],
    }


def _screening_stats(predictions: list[GNoMEPrediction]) -> dict[str, object]:
    by_ordering = {label: 0 for label in MAGNETIC_ORDERING_CLASSES}
    for item in predictions:
        by_ordering[item.predicted_ordering] = by_ordering.get(item.predicted_ordering, 0) + 1
    rare_earth_free = [item for item in predictions if _is_rare_earth_free(item)]
    room_temp_like = [
        item for item in predictions
        if item.predicted_ordering in {"FM", "FiM"}
        and item.predicted_transition_temperature is not None
        and item.predicted_transition_temperature >= 300.0
        and item.predicted_energy_above_hull <= 0.05
    ]
    return {
        "predicted_ordering_counts": by_ordering,
        "rare_earth_free_candidates": len(rare_earth_free),
        "stable_candidates_below_0p05_ev": sum(item.predicted_energy_above_hull <= 0.05 for item in predictions),
        "fm_or_fim_candidates": sum(item.predicted_ordering in {"FM", "FiM"} for item in predictions),
        "room_temperature_magnet_like_candidates": len(room_temp_like),
    }
