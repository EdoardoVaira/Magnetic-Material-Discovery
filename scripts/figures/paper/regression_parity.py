"""Generate held-out test-set parity plots from the trained checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_CACHE_ROOT = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "magnets-mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "magnets-xdg-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from torch_geometric.data import Batch
from tqdm import tqdm

from magnets.data.datasets import _infer_is_magnetic
from magnets.data.records import MAGNETIC_ORDERING_CLASSES, MaterialsProjectRecord
from magnets.graph import CrystalGraphBuilder, GraphConfig
from magnets.model import MagNet, ModelConfig
from magnets.utils import resolve_device


DEFAULT_RUN_DIR = ROOT / "runs" / "full_clean_v2_uncertainty_ordering"
DEFAULT_OUT_DIR = ROOT / "paper" / "figures"

INK = "#17202A"
MUTED = "#596673"
GRID = "#E5ECF2"
TEAL = "#176C72"
AMBER = "#B9771E"
BACKGROUND = "#FFFFFF"

TASKS = {
    "energy": {
        "output": "energy",
        "target": "y_energy",
        "mask": "energy_mask",
        "csv_true": "energy_true_ev_per_atom",
        "csv_pred": "energy_pred_ev_per_atom",
        "title": "Energy above hull",
        "label": "energy above hull",
        "unit": "eV/atom",
        "color": TEAL,
    },
    "magnetization": {
        "output": "magnetization",
        "target": "y_magnetization",
        "mask": "magnetization_mask",
        "csv_true": "moment_true_muB_per_atom",
        "csv_pred": "moment_pred_muB_per_atom",
        "title": "Magnetic moment",
        "label": "magnetic moment",
        "unit": r"$\mu_B$/atom",
        "color": AMBER,
    },
}


def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _load_model(metrics: dict[str, Any], checkpoint_path: Path, device: torch.device) -> MagNet:
    graph_config = GraphConfig(**metrics["graph_config"])
    model_config = ModelConfig(**metrics["model_config"])
    model = MagNet(
        edge_dim=graph_config.num_radial,
        num_classes=len(metrics["class_names"]),
        config=model_config,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _build_masked_graph(record: MaterialsProjectRecord, builder: CrystalGraphBuilder):
    if not record.has_any_label:
        raise ValueError("Record has no supervised targets.")

    graph = builder.build(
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

    magndata_afm = record.source == "magndata" and record.ordering == "AFM"
    graph.y_magnetization = torch.tensor(
        [0.0 if record.moment_per_atom is None else float(record.moment_per_atom)],
        dtype=torch.float32,
    )
    graph.magnetization_mask = torch.tensor(
        [record.moment_per_atom is not None and not magndata_afm],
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
        [0.0 if record.transition_temperature_k is None else float(record.transition_temperature_k)],
        dtype=torch.float32,
    )
    graph.transition_temperature_mask = torch.tensor(
        [record.transition_temperature_k is not None],
        dtype=torch.bool,
    )

    has_site_moments = (
        record.site_moments is not None
        and len(record.site_moments) == record.num_sites
        and not magndata_afm
    )
    if has_site_moments:
        graph.y_site_moments = torch.tensor(record.site_moments, dtype=torch.float32)
        graph.site_moment_mask = torch.ones(record.num_sites, dtype=torch.bool)
    else:
        graph.y_site_moments = torch.zeros(record.num_sites, dtype=torch.float32)
        graph.site_moment_mask = torch.zeros(record.num_sites, dtype=torch.bool)
    return graph


def _iter_test_batches(
    *,
    metrics: dict[str, Any],
    batch_size: int,
):
    dataset_info = metrics["dataset"]
    graph_config = GraphConfig(**metrics["graph_config"])
    builder = CrystalGraphBuilder(graph_config)
    raw_path = _resolve_repo_path(dataset_info["root"]) / "raw" / dataset_info["raw_filename"]
    test_indices = list(metrics["split_indices"]["test"])
    test_set = set(int(index) for index in test_indices)
    test_order = {int(index): position for position, index in enumerate(test_indices)}
    total_raw = int(metrics["dataset"]["metadata"]["num_graphs"]) + len(
        metrics["dataset"]["metadata"].get("skipped_material_ids", [])
    )

    graph_index = 0
    yielded = 0
    batch_items = []
    with raw_path.open("r", encoding="utf-8") as handle:
        iterator = tqdm(
            handle,
            total=total_raw,
            desc="Streaming raw dataset",
            unit="record",
            mininterval=1.0,
        )
        for line in iterator:
            if not line.strip():
                continue
            record = MaterialsProjectRecord.from_json(line)
            try:
                graph = _build_masked_graph(record, builder)
            except ValueError:
                continue

            current_index = graph_index
            graph_index += 1
            if current_index not in test_set:
                continue

            batch_items.append((current_index, test_order[current_index], graph))
            yielded += 1
            if len(batch_items) >= batch_size:
                iterator.set_postfix(test_graphs=yielded, refresh=False)
                yield batch_items
                batch_items = []

            if yielded == len(test_set):
                break

    if batch_items:
        iterator.set_postfix(test_graphs=yielded, refresh=False)
        yield batch_items
    if yielded != len(test_set):
        raise RuntimeError(f"Only found {yielded} of {len(test_set)} stored test-split graphs.")


@torch.no_grad()
def export_predictions(
    *,
    metrics: dict[str, Any],
    run_dir: Path,
    output_csv: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, dict[str, float | int | None]]:
    if num_workers != 0:
        print("Streaming export ignores --num-workers; graph construction runs in the main process.")
    model = _load_model(metrics, run_dir / "best_model.pt", device)

    rows: list[dict[str, str | int | float | None]] = []
    task_true: dict[str, list[float]] = {name: [] for name in TASKS}
    task_pred: dict[str, list[float]] = {name: [] for name in TASKS}

    for batch_items in _iter_test_batches(metrics=metrics, batch_size=batch_size):
        indices = [item[0] for item in batch_items]
        split_positions = [item[1] for item in batch_items]
        graphs = [item[2] for item in batch_items]
        num_graphs = len(graphs)
        material_ids = [str(getattr(graph, "material_id", "")) for graph in graphs]
        formulas = [str(getattr(graph, "formula", "")) for graph in graphs]

        batch = Batch.from_data_list(graphs).to(device)
        outputs = model(batch)

        row_batch: list[dict[str, str | int | float | None]] = []
        for local_index in range(num_graphs):
            row_batch.append(
                {
                    "test_position": int(split_positions[local_index]),
                    "dataset_index": int(indices[local_index]),
                    "material_id": material_ids[local_index],
                    "formula": formulas[local_index],
                }
            )

        for task_name, spec in TASKS.items():
            target = getattr(batch, spec["target"]).view(-1).detach().cpu().numpy()
            mask = getattr(batch, spec["mask"]).view(-1).detach().cpu().numpy().astype(bool)
            prediction = outputs[spec["output"]].view(-1).detach().cpu().numpy()
            for local_index in range(num_graphs):
                valid = bool(mask[local_index])
                true_value = float(target[local_index]) if valid else None
                pred_value = float(prediction[local_index]) if valid else None
                row_batch[local_index][spec["csv_true"]] = true_value
                row_batch[local_index][spec["csv_pred"]] = pred_value
                if valid:
                    task_true[task_name].append(float(target[local_index]))
                    task_pred[task_name].append(float(prediction[local_index]))

        rows.extend(row_batch)

    rows.sort(key=lambda row: int(row["test_position"]))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "test_position",
        "dataset_index",
        "material_id",
        "formula",
        "energy_true_ev_per_atom",
        "energy_pred_ev_per_atom",
        "moment_true_muB_per_atom",
        "moment_pred_muB_per_atom",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        task_name: _summarize(np.asarray(task_true[task_name]), np.asarray(task_pred[task_name]))
        for task_name in TASKS
    }


def _summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    if y_true.size == 0:
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "r2": None,
        }
    residual = y_pred - y_true
    variance = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = None if variance <= 0.0 else 1.0 - float(np.sum(residual**2)) / variance
    return {
        "n": int(y_true.size),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "bias": float(np.mean(residual)),
        "r2": r2,
    }


def _read_csv_arrays(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    values: dict[str, tuple[list[float], list[float]]] = {
        task_name: ([], [])
        for task_name in TASKS
    }
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for task_name, spec in TASKS.items():
                true_text = row.get(spec["csv_true"], "")
                pred_text = row.get(spec["csv_pred"], "")
                if true_text == "" or pred_text == "":
                    continue
                values[task_name][0].append(float(true_text))
                values[task_name][1].append(float(pred_text))
    return {
        task_name: (np.asarray(true_values), np.asarray(pred_values))
        for task_name, (true_values, pred_values) in values.items()
    }


def _density_values(x: np.ndarray, y: np.ndarray, limits: tuple[float, float], bins: int = 90) -> np.ndarray:
    hist, x_edges, y_edges = np.histogram2d(
        x,
        y,
        bins=bins,
        range=((limits[0], limits[1]), (limits[0], limits[1])),
    )
    x_index = np.clip(np.searchsorted(x_edges, x, side="right") - 1, 0, bins - 1)
    y_index = np.clip(np.searchsorted(y_edges, y, side="right") - 1, 0, bins - 1)
    return hist[x_index, y_index]


def _axis_limits(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    values = np.concatenate([y_true, y_pred])
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low = min(0.0, float(np.min(finite)))
    high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    padding = 0.055 * (high - low)
    return low - padding, high + padding


def _plot_panel(
    ax: plt.Axes,
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    summary: dict[str, float | int | None],
    spec: dict[str, str],
) -> None:
    limits = _axis_limits(y_true, y_pred)
    density = _density_values(y_true, y_pred, limits)
    order = np.argsort(density)
    color = spec["color"]
    cmap = LinearSegmentedColormap.from_list(
        f"{spec['output']}_density",
        ["#F6FAFA", color],
    )

    ax.scatter(
        y_true[order],
        y_pred[order],
        c=np.log1p(density[order]),
        cmap=cmap,
        s=9,
        alpha=0.78,
        linewidths=0,
        rasterized=True,
    )
    ax.plot(limits, limits, color=INK, linewidth=1.1, linestyle=(0, (4, 3)), alpha=0.82)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(spec["title"], loc="left", fontsize=10.8, fontweight="bold", color=INK, pad=7)
    ax.set_xlabel(f"DFT {spec['label']} ({spec['unit']})", color=MUTED, labelpad=6)
    ax.set_ylabel(f"Predicted {spec['label']} ({spec['unit']})", color=MUTED, labelpad=6)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=MUTED, labelsize=8.2, length=0)
    for spine in ax.spines.values():
        spine.set_color("#D5DEE7")
        spine.set_linewidth(0.8)

    mae = float(summary["mae"])
    rmse = float(summary["rmse"])
    bias = float(summary["bias"])
    n = int(summary["n"])
    r2 = summary["r2"]
    r2_text = "n/a" if r2 is None else f"{float(r2):.3f}"
    text = (
        f"MAE {mae:.3f}\n"
        f"RMSE {rmse:.3f}\n"
        f"bias {bias:+.3f}\n"
        f"$R^2$ {r2_text} | n={n:,}"
    )
    ax.text(
        0.045,
        0.955,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        color=INK,
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.04",
            "facecolor": "white",
            "edgecolor": "#D5DEE7",
            "linewidth": 0.8,
            "alpha": 0.95,
        },
    )


def make_figure(csv_path: Path, summary: dict[str, dict[str, float | int | None]], out_dir: Path) -> None:
    arrays = _read_csv_arrays(csv_path)

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "figure.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "savefig.bbox": "tight",
            "axes.facecolor": BACKGROUND,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.55), dpi=240, constrained_layout=True)
    for ax, task_name in zip(axes, TASKS):
        y_true, y_pred = arrays[task_name]
        _plot_panel(
            ax,
            y_true=y_true,
            y_pred=y_pred,
            summary=summary[task_name],
            spec=TASKS[task_name],
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "test_regression_parity.pdf"
    png_path = out_dir / "test_regression_parity.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=360)
    plt.close(fig)
    print(f"wrote {pdf_path}")
    print(f"wrote {png_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=None,
        help="Path for the exported held-out predictions CSV.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Reuse an existing predictions CSV and only regenerate the figure.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = _resolve_repo_path(args.run_dir)
    out_dir = _resolve_repo_path(args.out_dir)
    predictions_csv = (
        _resolve_repo_path(args.predictions_csv)
        if args.predictions_csv is not None
        else run_dir / "test_regression_parity_predictions.csv"
    )
    summary_path = run_dir / "test_regression_parity_summary.json"

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    device = resolve_device(args.device)
    if args.plot_only:
        arrays = _read_csv_arrays(predictions_csv)
        summary = {
            task_name: _summarize(y_true, y_pred)
            for task_name, (y_true, y_pred) in arrays.items()
        }
    else:
        summary = export_predictions(
            metrics=metrics,
            run_dir=run_dir,
            output_csv=predictions_csv,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figure(predictions_csv, summary, out_dir)
    if not args.plot_only:
        print(f"wrote {predictions_csv}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
