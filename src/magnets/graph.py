"""Periodic crystal graph construction and node/edge features."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from pymatgen.core import Element, Structure
from torch_geometric.data import Data


@dataclass(frozen=True)
class GraphConfig:
    cutoff: float = 5.0
    num_radial: int = 64
    radial_width: float = 0.5
    max_atomic_number: int = 118
    feature_version: str = "chem_node_geo_v2"

    def cache_key(self) -> str:
        cutoff = f"{self.cutoff:.2f}".replace(".", "p")
        width = f"{self.radial_width:.2f}".replace(".", "p")
        return f"{self.feature_version}_cutoff_{cutoff}_rbf_{self.num_radial}_width_{width}"


BLOCK_INDEX = {"s": 0, "p": 1, "d": 2, "f": 3}

NODE_SCALAR_FEATURE_DIM = 13


@lru_cache(maxsize=256)
def element_scalar_features(atomic_number: int) -> tuple[float, ...]:
    element = Element.from_Z(int(atomic_number))
    full_shell = element.full_electronic_structure
    max_n = max(shell[0] for shell in full_shell)

    valence_electrons = 0.0
    d_electrons = 0.0
    f_electrons = 0.0
    for n, orbital, electrons in full_shell:
        if orbital == "d":
            d_electrons += float(electrons)
        elif orbital == "f":
            f_electrons += float(electrons)
        if n == max_n:
            valence_electrons += float(electrons)
        elif orbital == "d" and n == (max_n - 1):
            valence_electrons += float(electrons)
        elif orbital == "f" and n == (max_n - 2):
            valence_electrons += float(electrons)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"No data available for .*")
        warnings.filterwarnings("ignore", message=r"No Pauling electronegativity for .*")
        electronegativity = _safe_float(getattr(element, "X", 0.0))
        atomic_radius = _radius_value(element.atomic_radius, element.atomic_radius_calculated)
        metallic_radius = _radius_value(getattr(element, "metallic_radius", None))
    mendeleev = _safe_float(getattr(element, "mendeleev_no", 0.0))
    block = getattr(element, "block", None)
    block_index = BLOCK_INDEX.get(block, -1)

    block_one_hot = [0.0, 0.0, 0.0, 0.0]
    if block_index >= 0:
        block_one_hot[block_index] = 1.0

    return (
        float((element.group or 0) / 18.0),
        float((element.row or 0) / 7.0),
        electronegativity / 4.0,
        atomic_radius / 3.0,
        metallic_radius / 3.0,
        valence_electrons / 16.0,
        d_electrons / 10.0,
        f_electrons / 14.0,
        mendeleev / 103.0,
        *block_one_hot,
    )


def build_node_scalar_features(atomic_numbers: torch.Tensor) -> torch.Tensor:
    rows = [element_scalar_features(int(z)) for z in atomic_numbers.tolist()]
    return torch.tensor(rows, dtype=torch.float32)


def _radius_value(*candidates) -> float:
    for value in candidates:
        if value is None:
            continue
        try:
            return _safe_float(value)
        except TypeError:
            continue
    return 0.0


def _safe_float(value) -> float:
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(resolved):
        return 0.0
    return resolved


NODE_GEOMETRY_FEATURE_DIM = 10


class GaussianRadialBasis:
    def __init__(self, cutoff: float, num_radial: int, width: float) -> None:
        self.cutoff = cutoff
        self.num_radial = num_radial
        self.width = width
        self.centers = torch.linspace(0.0, cutoff, num_radial)
        self.gamma = 1.0 / max(width * width, 1e-12)

    def __call__(self, distances: torch.Tensor) -> torch.Tensor:
        centered = distances.unsqueeze(-1) - self.centers.to(distances.device)
        basis = torch.exp(-self.gamma * centered.pow(2))
        cutoff_ratio = (distances / max(self.cutoff, 1e-6)).clamp(min=0.0, max=1.0)
        envelope = 0.5 * (torch.cos(torch.pi * cutoff_ratio) + 1.0)
        return basis * envelope.unsqueeze(-1)


class CrystalGraphBuilder:
    def __init__(self, config: GraphConfig | None = None) -> None:
        self.config = config or GraphConfig()
        self.radial_basis = GaussianRadialBasis(
            cutoff=self.config.cutoff,
            num_radial=self.config.num_radial,
            width=self.config.radial_width,
        )

    def build(
        self,
        structure: Structure,
        *,
        target: float | int,
        target_dtype: torch.dtype = torch.float32,
        material_id: str | None = None,
        formula: str | None = None,
    ) -> Data:
        center_indices, neighbor_indices, image_offsets, distances = structure.get_neighbor_list(
            self.config.cutoff
        )
        if len(distances) == 0:
            raise ValueError("No neighbors found within the cutoff.")

        cart_coords = np.asarray(structure.cart_coords, dtype=np.float32)
        lattice = np.asarray(structure.lattice.matrix, dtype=np.float32)
        image_offsets = np.asarray(image_offsets, dtype=np.float32)
        cartesian_offsets = image_offsets @ lattice
        edge_vectors = cart_coords[neighbor_indices] + cartesian_offsets - cart_coords[center_indices]
        atomic_numbers = torch.tensor([_site_atomic_number(site) for site in structure], dtype=torch.long)

        edge_distance = torch.as_tensor(distances, dtype=torch.float32)
        edge_vectors_tensor = torch.as_tensor(edge_vectors, dtype=torch.float32)
        node_scalar_features = build_node_scalar_features(atomic_numbers)
        node_geometry_features = _compute_node_geometry_features(
            num_nodes=len(structure),
            center_indices=center_indices,
            neighbor_indices=neighbor_indices,
            edge_vectors=edge_vectors_tensor,
            edge_distance=edge_distance,
            neighbor_atomic_numbers=atomic_numbers[torch.as_tensor(neighbor_indices, dtype=torch.long)],
            cutoff=self.config.cutoff,
        )
        data = Data(
            z=atomic_numbers,
            node_scalar_features=node_scalar_features,
            node_geometry_features=node_geometry_features,
            pos=torch.as_tensor(cart_coords, dtype=torch.float32),
            lattice=torch.as_tensor(lattice, dtype=torch.float32).unsqueeze(0),
            edge_index=torch.tensor(
                np.vstack([center_indices, neighbor_indices]),
                dtype=torch.long,
            ),
            edge_attr=self.radial_basis(edge_distance),
            edge_distance=edge_distance.unsqueeze(-1),
            edge_vector=edge_vectors_tensor,
            cell_offset=torch.as_tensor(image_offsets, dtype=torch.float32),
            y=torch.tensor([target], dtype=target_dtype),
            num_nodes=len(structure),
        )
        if "triplet" in self.config.feature_version:
            triplet_edge_index, triplet_angle = _build_triplet_interactions(
                num_nodes=len(structure),
                center_indices=center_indices,
                edge_vectors=edge_vectors_tensor,
                edge_distance=edge_distance,
            )
            data.triplet_edge_index = triplet_edge_index
            data.triplet_angle = triplet_angle
        if material_id is not None:
            data.material_id = material_id
        if formula is not None:
            data.formula = formula
        return data


def _site_atomic_number(site: object) -> int:
    specie = getattr(site, "specie", None)
    if specie is not None:
        return int(specie.Z)

    species = getattr(site, "species", None)
    if species is None:
        raise ValueError("Site is missing both specie and species information.")

    best_atomic_number: int | None = None
    best_occupancy = -1.0
    for entry, occupancy in species.items():
        if occupancy is None:
            continue
        occupancy_value = float(occupancy)
        if occupancy_value <= 0.0:
            continue
        atomic_number = getattr(entry, "Z", None)
        if atomic_number is None and getattr(entry, "element", None) is not None:
            atomic_number = getattr(entry.element, "Z", None)
        if atomic_number is None:
            continue
        if occupancy_value > best_occupancy:
            best_atomic_number = int(atomic_number)
            best_occupancy = occupancy_value

    if best_atomic_number is None:
        raise ValueError("Could not infer an atomic number from a disordered site.")
    return best_atomic_number


def _build_center_edge_groups(
    center_indices: np.ndarray,
    *,
    num_nodes: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    counts = np.bincount(center_indices, minlength=num_nodes)
    groups: list[torch.Tensor] = [torch.empty(0, dtype=torch.long) for _ in range(num_nodes)]
    if center_indices.size == 0:
        return groups, torch.zeros(num_nodes, dtype=torch.float32)

    order = np.argsort(center_indices, kind="stable")
    offset = 0
    for node_index, count in enumerate(counts):
        count_int = int(count)
        if count_int > 0:
            groups[node_index] = torch.as_tensor(order[offset : offset + count_int], dtype=torch.long)
        offset += count_int

    return groups, torch.as_tensor(counts, dtype=torch.float32)


def _compute_node_geometry_features(
    *,
    num_nodes: int,
    center_indices: np.ndarray,
    neighbor_indices: np.ndarray,
    edge_vectors: torch.Tensor,
    edge_distance: torch.Tensor,
    neighbor_atomic_numbers: torch.Tensor,
    cutoff: float,
) -> torch.Tensor:
    features = torch.zeros((num_nodes, NODE_GEOMETRY_FEATURE_DIM), dtype=torch.float32)
    center_edge_groups, counts = _build_center_edge_groups(center_indices, num_nodes=num_nodes)
    unit_vectors = edge_vectors / edge_distance.clamp(min=1e-6).unsqueeze(-1)
    log_norm = torch.log(torch.tensor(33.0, dtype=torch.float32))
    cutoff_tensor = torch.tensor(cutoff, dtype=torch.float32)

    for node_index, edge_ids in enumerate(center_edge_groups):
        if edge_ids.numel() == 0:
            continue

        node_distances = edge_distance.index_select(0, edge_ids)
        node_units = unit_vectors.index_select(0, edge_ids)
        node_neighbor_z = neighbor_atomic_numbers.index_select(0, edge_ids).to(torch.float32)

        mean_distance = node_distances.mean()
        std_distance = node_distances.std(unbiased=False)
        min_distance = node_distances.min()
        max_distance = node_distances.max()
        mean_neighbor_z = node_neighbor_z.mean()
        std_neighbor_z = node_neighbor_z.std(unbiased=False)
        dipole_norm = node_units.mean(dim=0).norm()

        orientation_tensor = (node_units.unsqueeze(-1) * node_units.unsqueeze(-2)).mean(dim=0)
        tensor_fro = orientation_tensor.norm()
        tensor_det = torch.det(orientation_tensor).clamp(min=0.0)

        features[node_index, 0] = torch.log1p(counts[node_index]) / log_norm
        features[node_index, 1] = mean_distance / cutoff_tensor
        features[node_index, 2] = std_distance / cutoff_tensor
        features[node_index, 3] = min_distance / cutoff_tensor
        features[node_index, 4] = max_distance / cutoff_tensor
        features[node_index, 5] = mean_neighbor_z / 118.0
        features[node_index, 6] = std_neighbor_z / 118.0
        features[node_index, 7] = dipole_norm
        features[node_index, 8] = tensor_fro
        features[node_index, 9] = tensor_det * 27.0

    return features


def _build_triplet_interactions(
    *,
    num_nodes: int,
    center_indices: np.ndarray,
    edge_vectors: torch.Tensor,
    edge_distance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    center_edge_groups, _ = _build_center_edge_groups(center_indices, num_nodes=num_nodes)
    unit_vectors = edge_vectors / edge_distance.clamp(min=1e-6).unsqueeze(-1)

    source_triplets: list[torch.Tensor] = []
    target_triplets: list[torch.Tensor] = []
    triplet_angles: list[torch.Tensor] = []

    for edge_ids in center_edge_groups:
        degree = int(edge_ids.numel())
        if degree <= 1:
            continue

        row = edge_ids.repeat_interleave(degree)
        col = edge_ids.repeat(degree)
        mask = row != col
        triplet_src = row[mask]
        triplet_dst = col[mask]
        cosine = (
            unit_vectors.index_select(0, triplet_src) * unit_vectors.index_select(0, triplet_dst)
        ).sum(dim=-1).clamp(min=-1.0, max=1.0)
        angle = torch.arccos(cosine)

        source_triplets.append(triplet_src)
        target_triplets.append(triplet_dst)
        triplet_angles.append(angle)

    if not source_triplets:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0,), dtype=torch.float32),
        )

    return (
        torch.stack(
            [
                torch.cat(source_triplets, dim=0),
                torch.cat(target_triplets, dim=0),
            ],
            dim=0,
        ),
        torch.cat(triplet_angles, dim=0).to(torch.float32),
    )
