"""PyTorch Geometric datasets built from unified records."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path

import torch
from torch_geometric.data import InMemoryDataset
from tqdm.auto import tqdm

from magnets.data.records import MAGNETIC_ORDERING_CLASSES, load_records
from magnets.graph import CrystalGraphBuilder, GraphConfig


def _infer_is_magnetic(record) -> bool | None:
    if getattr(record, "ordering", None) in MAGNETIC_ORDERING_CLASSES:
        return bool(record.ordering != "NM")

    site_moments = getattr(record, "site_moments", None)
    num_sites = getattr(record, "num_sites", None)
    if site_moments is not None and num_sites is not None and len(site_moments) == num_sites:
        return bool(max(abs(float(value)) for value in site_moments) >= 0.1)

    moment_per_atom = getattr(record, "moment_per_atom", None)
    if moment_per_atom is not None:
        return bool(abs(float(moment_per_atom)) >= 0.1)

    return None


class BaseCrystalDataset(InMemoryDataset, ABC):
    cache_label = ""

    def __init__(
        self,
        root: str | Path,
        *,
        raw_filename: str = "mp_magnetization.jsonl",
        graph_config: GraphConfig | None = None,
        load_processed: bool = True,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ) -> None:
        self.raw_filename = raw_filename
        self.graph_config = graph_config or GraphConfig()
        self.load_processed = load_processed
        self.builder = CrystalGraphBuilder(self.graph_config)
        self.metadata: dict[str, object] = {}
        super().__init__(str(root), transform, pre_transform, pre_filter)
        if not self.load_processed:
            self.data = None
            self.slices = None
            return
        payload = torch.load(self.processed_paths[0], weights_only=False)
        self.data = payload["data"]
        self.slices = payload["slices"]
        self.metadata = payload.get("metadata", {})

    @property
    def raw_file_names(self) -> list[str]:
        return [self.raw_filename]

    @property
    def processed_file_names(self) -> list[str]:
        stem = Path(self.raw_filename).stem
        prefix = f"{stem}_{self.cache_label}" if self.cache_label else stem
        return [f"{prefix}_{self.graph_config.cache_key()}.pt"]

    def process(self) -> None:
        records = self.load_source_records(self.raw_paths[0])
        data_list = []
        accepted_records = []
        skipped: list[str] = []

        for record in tqdm(records, desc="Building crystal graphs", unit="material"):
            try:
                graph = self.build_graph_from_record(record)
            except ValueError:
                skipped.append(record.material_id)
                continue

            if self.pre_filter is not None and not self.pre_filter(graph):
                continue
            if self.pre_transform is not None:
                graph = self.pre_transform(graph)
            data_list.append(graph)
            accepted_records.append(record)

        if not data_list:
            raise RuntimeError("Graph construction produced an empty dataset.")

        data, slices = self.collate(data_list)
        metadata = {
            "num_graphs": len(data_list),
            "skipped_material_ids": skipped,
            "graph_config": asdict(self.graph_config),
        }
        metadata.update(self.extra_metadata(accepted_records))
        torch.save(
            {
                "data": data,
                "slices": slices,
                "metadata": metadata,
            },
            self.processed_paths[0],
        )

    @abstractmethod
    def load_source_records(self, path: str | Path) -> list[object]:
        raise NotImplementedError

    @abstractmethod
    def build_graph_from_record(self, record: object):
        raise NotImplementedError

    def extra_metadata(self, accepted_records: list[object]) -> dict[str, object]:
        return {}


class CrystalMagneticBenchmarkDataset(BaseCrystalDataset):
    def __init__(
        self,
        root: str | Path,
        *,
        raw_filename: str = "mp_magnetic_benchmark.jsonl",
        graph_config: GraphConfig | None = None,
        require_site_moments: bool = False,
        load_processed: bool = True,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ) -> None:
        self.require_site_moments = require_site_moments
        self.cache_label = (
            "magnetic_benchmark_moment_per_atom_with_site_moments"
            if require_site_moments
            else "magnetic_benchmark_moment_per_atom"
        )
        super().__init__(
            root,
            raw_filename=raw_filename,
            graph_config=graph_config,
            load_processed=load_processed,
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
        )

    def load_source_records(self, path: str | Path) -> list[object]:
        return load_records(path)

    def build_graph_from_record(self, record: object):
        if record.energy_above_hull is None:
            raise ValueError("Missing energy_above_hull.")
        if record.total_magnetization is None:
            raise ValueError("Missing total_magnetization.")
        if record.ordering not in MAGNETIC_ORDERING_CLASSES:
            raise ValueError("Missing known magnetic ordering.")
        if self.require_site_moments:
            if record.site_moments is None or len(record.site_moments) != record.num_sites:
                raise ValueError("Missing aligned site moments.")

        graph = self.builder.build(
            record.to_structure(),
            target=record.moment_per_atom,
            material_id=record.material_id,
            formula=record.formula,
        )
        graph.y_magnetization = torch.tensor([float(record.moment_per_atom)], dtype=torch.float32)
        graph.y_total_magnetization = torch.tensor([float(record.total_magnetization)], dtype=torch.float32)
        graph.y_energy = torch.tensor([float(record.energy_above_hull)], dtype=torch.float32)
        graph.y_formation_energy = torch.tensor(
            [0.0 if record.formation_energy_per_atom is None else float(record.formation_energy_per_atom)],
            dtype=torch.float32,
        )
        graph.formation_energy_mask = torch.tensor(
            [record.formation_energy_per_atom is not None],
            dtype=torch.bool,
        )
        graph.y_band_gap = torch.tensor(
            [0.0 if record.band_gap is None else float(record.band_gap)],
            dtype=torch.float32,
        )
        graph.band_gap_mask = torch.tensor([record.band_gap is not None], dtype=torch.bool)
        graph.y_ordering = torch.tensor(
            [MAGNETIC_ORDERING_CLASSES.index(record.ordering)],
            dtype=torch.long,
        )
        graph.ordering = record.ordering
        graph.energy_above_hull = float(record.energy_above_hull)
        graph.moment_per_atom = float(record.moment_per_atom)
        graph.total_magnetization = float(record.total_magnetization)
        is_magnetic = _infer_is_magnetic(record)
        graph.y_is_magnetic = torch.tensor([0.0 if is_magnetic is None else float(is_magnetic)], dtype=torch.float32)
        graph.magnetic_mask = torch.tensor([is_magnetic is not None], dtype=torch.bool)
        if record.site_moments is not None and len(record.site_moments) == record.num_sites:
            graph.y_site_moments = torch.tensor(record.site_moments, dtype=torch.float32)
            graph.site_moment_mask = torch.ones(record.num_sites, dtype=torch.bool)
        else:
            graph.y_site_moments = torch.zeros(record.num_sites, dtype=torch.float32)
            graph.site_moment_mask = torch.zeros(record.num_sites, dtype=torch.bool)
        return graph

    def extra_metadata(self, accepted_records: list[object]) -> dict[str, object]:
        class_counts = {label: 0 for label in MAGNETIC_ORDERING_CLASSES}
        stable_count = 0
        energy_values: list[float] = []
        formation_energy_count = 0
        band_gap_count = 0
        site_moment_count = 0

        for record in accepted_records:
            class_counts[record.ordering] += 1
            if record.is_stable:
                stable_count += 1
            if record.energy_above_hull is not None:
                energy_values.append(float(record.energy_above_hull))
            if record.formation_energy_per_atom is not None:
                formation_energy_count += 1
            if record.band_gap is not None:
                band_gap_count += 1
            if record.site_moments is not None and len(record.site_moments) == record.num_sites:
                site_moment_count += 1

        payload: dict[str, object] = {
            "class_counts": class_counts,
            "class_names": list(MAGNETIC_ORDERING_CLASSES),
            "stable_fraction": stable_count / max(len(accepted_records), 1),
            "magnetization_target": "moment_per_atom",
            "site_moment_coverage": site_moment_count / max(len(accepted_records), 1),
            "formation_energy_coverage": formation_energy_count / max(len(accepted_records), 1),
            "band_gap_coverage": band_gap_count / max(len(accepted_records), 1),
        }
        if energy_values:
            payload["mean_energy_above_hull"] = sum(energy_values) / len(energy_values)
        return payload


class CrystalMaskedMagneticDataset(BaseCrystalDataset):
    cache_label = "magnetic_masked_multitask"

    def load_source_records(self, path: str | Path) -> list[object]:
        return load_records(path)

    def build_graph_from_record(self, record: object):
        if not record.has_any_label:
            raise ValueError("Record has no supervised targets.")

        graph = self.builder.build(
            record.to_structure(),
            target=0.0 if record.moment_per_atom is None else float(record.moment_per_atom),
            material_id=record.material_id,
            formula=record.formula,
        )
        graph.y_energy = torch.tensor(
            [0.0 if record.energy_above_hull is None else float(record.energy_above_hull)],
            dtype=torch.float32,
        )
        graph.energy_mask = torch.tensor([record.energy_above_hull is not None], dtype=torch.bool)
        graph.y_formation_energy = torch.tensor(
            [0.0 if record.formation_energy_per_atom is None else float(record.formation_energy_per_atom)],
            dtype=torch.float32,
        )
        graph.formation_energy_mask = torch.tensor(
            [record.formation_energy_per_atom is not None],
            dtype=torch.bool,
        )
        graph.y_band_gap = torch.tensor(
            [0.0 if record.band_gap is None else float(record.band_gap)],
            dtype=torch.float32,
        )
        graph.band_gap_mask = torch.tensor([record.band_gap is not None], dtype=torch.bool)
        # MAGNDATA net moments are zero by AFM cancellation — not comparable to
        # MP/JARVIS |total_mag|/N, so mask them out to avoid conflicting supervision.
        _magndata_afm = record.source == "magndata" and record.ordering == "AFM"
        graph.y_magnetization = torch.tensor(
            [0.0 if record.moment_per_atom is None else float(record.moment_per_atom)],
            dtype=torch.float32,
        )
        graph.magnetization_mask = torch.tensor(
            [record.moment_per_atom is not None and not _magndata_afm],
            dtype=torch.bool,
        )
        graph.y_total_magnetization = torch.tensor(
            [0.0 if record.total_magnetization is None else float(record.total_magnetization)],
            dtype=torch.float32,
        )
        has_ordering = record.ordering in MAGNETIC_ORDERING_CLASSES
        graph.y_ordering = torch.tensor(
            [0 if not has_ordering else MAGNETIC_ORDERING_CLASSES.index(record.ordering)],
            dtype=torch.long,
        )
        graph.ordering_mask = torch.tensor([has_ordering], dtype=torch.bool)
        graph.ordering = record.ordering or "Unknown"
        graph.energy_above_hull = (
            float("nan") if record.energy_above_hull is None else float(record.energy_above_hull)
        )
        graph.moment_per_atom = (
            float("nan") if record.moment_per_atom is None else float(record.moment_per_atom)
        )
        graph.total_magnetization = (
            float("nan") if record.total_magnetization is None else float(record.total_magnetization)
        )
        is_magnetic = _infer_is_magnetic(record)
        graph.y_is_magnetic = torch.tensor([0.0 if is_magnetic is None else float(is_magnetic)], dtype=torch.float32)
        graph.magnetic_mask = torch.tensor([is_magnetic is not None], dtype=torch.bool)

        graph.y_transition_temperature = torch.tensor(
            [
                0.0
                if record.transition_temperature_k is None
                else float(record.transition_temperature_k)
            ],
            dtype=torch.float32,
        )
        graph.transition_temperature_mask = torch.tensor(
            [record.transition_temperature_k is not None], dtype=torch.bool
        )

        # MAGNDATA sublattice moments use a different convention than MP/JARVIS
        _has_site_moments = (
            record.site_moments is not None
            and len(record.site_moments) == record.num_sites
            and not _magndata_afm
        )
        if _has_site_moments:
            graph.y_site_moments = torch.tensor(record.site_moments, dtype=torch.float32)
            graph.site_moment_mask = torch.ones(record.num_sites, dtype=torch.bool)
        else:
            graph.y_site_moments = torch.zeros(record.num_sites, dtype=torch.float32)
            graph.site_moment_mask = torch.zeros(record.num_sites, dtype=torch.bool)
        return graph

    def extra_metadata(self, accepted_records: list[object]) -> dict[str, object]:
        class_counts = {label: 0 for label in MAGNETIC_ORDERING_CLASSES}
        stable_count = 0
        energy_count = 0
        formation_energy_count = 0
        band_gap_count = 0
        magnetization_count = 0
        ordering_count = 0
        site_moment_count = 0
        transition_temperature_count = 0
        transition_temperature_hint_count = 0
        energy_values: list[float] = []
        tc_values: list[float] = []
        tc_hint_values: list[float] = []

        for record in accepted_records:
            if record.is_stable:
                stable_count += 1
            if record.energy_above_hull is not None:
                energy_count += 1
                energy_values.append(float(record.energy_above_hull))
            if record.formation_energy_per_atom is not None:
                formation_energy_count += 1
            if record.band_gap is not None:
                band_gap_count += 1
            if record.moment_per_atom is not None:
                magnetization_count += 1
            if record.ordering in MAGNETIC_ORDERING_CLASSES:
                ordering_count += 1
                class_counts[record.ordering] += 1
            if record.site_moments is not None and len(record.site_moments) == record.num_sites:
                site_moment_count += 1
            if record.transition_temperature_k is not None:
                transition_temperature_count += 1
                tc_values.append(float(record.transition_temperature_k))
            if getattr(record, "transition_temperature_hint_k", None) is not None:
                transition_temperature_hint_count += 1
                tc_hint_values.append(float(record.transition_temperature_hint_k))

        n = max(len(accepted_records), 1)
        payload: dict[str, object] = {
            "class_counts": class_counts,
            "class_names": list(MAGNETIC_ORDERING_CLASSES),
            "stable_fraction": stable_count / n,
            "energy_label_coverage": energy_count / n,
            "formation_energy_label_coverage": formation_energy_count / n,
            "band_gap_label_coverage": band_gap_count / n,
            "magnetization_label_coverage": magnetization_count / n,
            "ordering_label_coverage": ordering_count / n,
            "site_moment_coverage": site_moment_count / n,
            "transition_temperature_coverage": transition_temperature_count / n,
            "transition_temperature_hint_coverage": transition_temperature_hint_count / n,
            "magnetization_target": "moment_per_atom",
        }
        if energy_values:
            payload["mean_energy_above_hull"] = sum(energy_values) / len(energy_values)
        if tc_values:
            payload["mean_transition_temperature_k"] = sum(tc_values) / len(tc_values)
        if tc_hint_values:
            payload["mean_transition_temperature_hint_k"] = sum(tc_hint_values) / len(tc_hint_values)
        return payload
