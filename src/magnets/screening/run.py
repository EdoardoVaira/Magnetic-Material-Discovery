"""CLI: screen GNoME structures or merge shards. Run with `python -m magnets.screening.run`."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.data import Batch
from tqdm.auto import tqdm

from magnets.data.records import MAGNETIC_ORDERING_CLASSES
from magnets.graph import CrystalGraphBuilder, GraphConfig
from magnets.model import MagNet, ModelConfig
from magnets.screening.candidates import GNoMEPrediction, GNoMEScreeningConfig
from magnets.screening.report import write_gnome_report
from magnets.utils import resolve_device


def run_gnome_screen(config: GNoMEScreeningConfig) -> tuple[list[GNoMEPrediction], dict[str, object]]:
    metrics = json.loads((config.run_dir / "metrics.json").read_text(encoding="utf-8"))
    graph_config = GraphConfig(**metrics["graph_config"])
    model_config = ModelConfig(**metrics["model_config"])
    class_names = metrics.get("class_names", list(MAGNETIC_ORDERING_CLASSES))

    builder = CrystalGraphBuilder(graph_config)
    device = resolve_device(config.device)
    model = MagNet(
        edge_dim=graph_config.num_radial,
        num_classes=len(class_names),
        config=model_config,
    ).to(device)
    checkpoint = torch.load(config.run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    filtered_total = count_filtered_rows(config)
    predictions: list[GNoMEPrediction] = []
    batch_graphs = []
    batch_rows = []
    skipped = 0

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Issues encountered while parsing CIF:.*",
            category=UserWarning,
        )
        with zipfile.ZipFile(config.cif_zip) as archive:
            iterator = tqdm(
                _iter_filtered_rows(config),
                total=filtered_total,
                desc="Screening GNoME",
                unit="material",
            )
            for row in iterator:
                try:
                    structure = _load_gnome_structure(archive, row["material_id"])
                    graph = builder.build(
                        structure,
                        target=0.0,
                        material_id=row["material_id"],
                        formula=row["formula"],
                    )
                except Exception:
                    skipped += 1
                    iterator.set_postfix(predicted=len(predictions), skipped=skipped)
                    continue

                batch_graphs.append(graph)
                batch_rows.append(row)
                if len(batch_graphs) >= config.batch_size:
                    predictions.extend(_predict_batch(model, batch_graphs, batch_rows, class_names, device, config))
                    batch_graphs = []
                    batch_rows = []
                    iterator.set_postfix(predicted=len(predictions), skipped=skipped)

            if batch_graphs:
                predictions.extend(_predict_batch(model, batch_graphs, batch_rows, class_names, device, config))
                iterator.set_postfix(predicted=len(predictions), skipped=skipped)

    predictions.sort(key=lambda item: item.score, reverse=True)
    summary = {
        "source_run": str(config.run_dir),
        "summary_csv": str(config.summary_csv),
        "cif_zip": str(config.cif_zip),
        "device": str(device),
        "filters": {
            "required_elements": list(config.required_elements),
            "allowed_elements": list(config.allowed_elements),
            "max_sites": config.max_sites,
            "max_elements": config.max_elements,
            "max_candidates": config.max_candidates,
            "shard_index": config.shard_index,
            "num_shards": config.num_shards,
        },
        "screened_rows": filtered_total,
        "successful_predictions": len(predictions),
        "skipped_structures": skipped,
    }
    return predictions, summary


def count_filtered_rows(config: GNoMEScreeningConfig) -> int:
    return sum(1 for _ in _iter_filtered_rows(config))


def _iter_filtered_rows(config: GNoMEScreeningConfig):
    required = set(config.required_elements)
    allowed = set(config.allowed_elements)
    with config.summary_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        matched_count = 0
        for row in reader:
            elements = tuple(ast.literal_eval(row["Elements"]))
            if len(elements) > config.max_elements:
                continue
            if required and not required.intersection(elements):
                continue
            if allowed and not set(elements).issubset(allowed):
                continue
            num_sites = int(row["NSites"])
            if num_sites > config.max_sites:
                continue
            if config.max_candidates is not None and matched_count >= config.max_candidates:
                break
            if config.num_shards > 1 and (matched_count % config.num_shards) != config.shard_index:
                matched_count += 1
                continue

            yield {
                "material_id": row["MaterialId"],
                "formula": row["Reduced Formula"],
                "composition": row["Composition"],
                "elements": tuple(sorted(elements)),
                "num_sites": num_sites,
                "crystal_system": row["Crystal System"],
                "space_group": row["Space Group"],
            }
            matched_count += 1


def _load_gnome_structure(archive: zipfile.ZipFile, material_id: str) -> Structure:
    member = f"by_id/{material_id}.CIF"
    with archive.open(member) as handle:
        cif_text = handle.read().decode("utf-8")
    return Structure.from_str(cif_text, fmt="cif")


@torch.no_grad()
def _predict_batch(
    model: torch.nn.Module,
    graphs: list,
    rows: list[dict[str, object]],
    class_names: list[str],
    device: torch.device,
    config: GNoMEScreeningConfig,
) -> list[GNoMEPrediction]:
    batch = Batch.from_data_list(graphs).to(device)
    outputs = model(batch)
    energy = outputs["energy"].detach().cpu().numpy()
    formation_energy = outputs["formation_energy"].detach().cpu().numpy()
    band_gap = outputs["band_gap"].detach().cpu().numpy()
    moment = outputs["magnetization"].detach().cpu().numpy()
    site_moments = outputs["site_moments"].detach().cpu().numpy()
    transition_temperature = None
    if "transition_temperature" in outputs:
        transition_temperature = outputs["transition_temperature"].detach().cpu().numpy()
    moment_from_sites = None
    if "magnetization_from_sites" in outputs:
        moment_from_sites = outputs["magnetization_from_sites"].detach().cpu().numpy()
    magnetic_prob = None
    if "magnetic_logits" in outputs:
        magnetic_prob = torch.sigmoid(outputs["magnetic_logits"]).detach().cpu().numpy()
    if "ordering_log_probs" in outputs:
        probs = outputs["ordering_log_probs"].exp().detach().cpu().numpy()
    else:
        probs = torch.softmax(outputs["ordering_logits"], dim=-1).detach().cpu().numpy()
    preds = probs.argmax(axis=1)
    ptr = batch.ptr.detach().cpu().numpy()

    resolved: list[GNoMEPrediction] = []
    for index, row in enumerate(rows):
        row_probs = {label: float(probs[index, class_idx]) for class_idx, label in enumerate(class_names)}
        fm_prob = row_probs.get("FM", 0.0)
        fim_prob = row_probs.get("FiM", 0.0)
        afm_prob = row_probs.get("AFM", 0.0)
        row_site_moments = tuple(float(value) for value in site_moments[ptr[index] : ptr[index + 1]])
        stable = max(0.0, 1.0 - max(float(energy[index]), 0.0) / max(config.stability_reference, 1e-6))
        magnetic_ordering_score = fm_prob + (0.8 * fim_prob) + (0.35 * afm_prob)
        if magnetic_prob is not None:
            magnetic_ordering_score *= float(magnetic_prob[index])
        transition_score = 1.0
        if transition_temperature is not None:
            transition_score = min(max(float(transition_temperature[index]), 0.0) / 300.0, 1.5)
        metallicity_score = 1.0 / (1.0 + max(float(band_gap[index]), 0.0))
        score = (
            max(float(moment[index]), 0.0)
            * (0.15 + 0.85 * magnetic_ordering_score)
            * stable
            * (0.75 + 0.25 * metallicity_score)
            * (0.6 + 0.4 * transition_score)
        )
        resolved.append(
            GNoMEPrediction(
                material_id=str(row["material_id"]),
                formula=str(row["formula"]),
                composition=str(row["composition"]),
                elements=tuple(row["elements"]),
                num_sites=int(row["num_sites"]),
                crystal_system=str(row["crystal_system"]),
                space_group=str(row["space_group"]),
                predicted_energy_above_hull=float(energy[index]),
                predicted_formation_energy_per_atom=float(formation_energy[index]),
                predicted_band_gap=float(band_gap[index]),
                predicted_moment_per_atom=float(moment[index]),
                predicted_transition_temperature=(
                    None if transition_temperature is None else float(transition_temperature[index])
                ),
                predicted_moment_from_sites=(
                    None if moment_from_sites is None else float(moment_from_sites[index])
                ),
                predicted_site_moments=row_site_moments,
                predicted_site_moment_mean=float(np.mean(row_site_moments)),
                predicted_site_moment_abs_mean=float(np.mean(np.abs(row_site_moments))),
                predicted_is_magnetic_probability=(
                    None if magnetic_prob is None else float(magnetic_prob[index])
                ),
                predicted_ordering=class_names[int(preds[index])],
                ordering_probs=row_probs,
                score=float(score),
            )
        )
    return resolved


def _build_screen_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Screen GNoME structures for magnetic materials, or merge sharded results."
    )
    subparsers = parser.add_subparsers(dest="command")

    # Default (no subcommand) = screen
    parser.add_argument("--run-dir", type=Path, default=Path("runs/masked_multitask_mp_large_v2"))
    parser.add_argument("--summary-csv", type=Path, default=Path("data/gnome/stable_materials_summary.csv"))
    parser.add_argument("--cif-zip", type=Path, default=Path("data/gnome/by_id.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/gnome_screen_masked"))
    parser.add_argument("--required-elements", type=str, default="Fe,Co,Ni,Mn,Cr")
    parser.add_argument("--allowed-elements", type=str, default="")
    parser.add_argument("--max-sites", type=int, default=40)
    parser.add_argument("--max-elements", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--report-examples", type=int, default=12)

    # Merge subcommand
    merge_parser = subparsers.add_parser("merge", help="Merge sharded screening outputs into one report.")
    merge_parser.add_argument("--run-dir", type=Path, required=True)
    merge_parser.add_argument("--summary-csv", type=Path, required=True)
    merge_parser.add_argument("--cif-zip", type=Path, required=True)
    merge_parser.add_argument("--shards-dir", type=Path, required=True)
    merge_parser.add_argument("--output-dir", type=Path, required=True)
    merge_parser.add_argument("--top-k", type=int, default=200)
    merge_parser.add_argument("--report-examples", type=int, default=16)

    return parser


def _run_screen(args) -> None:
    config = GNoMEScreeningConfig(
        summary_csv=args.summary_csv,
        cif_zip=args.cif_zip,
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        required_elements=tuple(item.strip() for item in args.required_elements.split(",") if item.strip()),
        allowed_elements=tuple(item.strip() for item in args.allowed_elements.split(",") if item.strip()),
        max_sites=args.max_sites,
        max_elements=args.max_elements,
        max_candidates=args.max_candidates,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        batch_size=args.batch_size,
        device=args.device,
        top_k=args.top_k,
        report_examples=args.report_examples,
    )

    predictions, summary = run_gnome_screen(config)
    outputs = write_gnome_report(predictions=predictions, config=config, summary=summary)

    top_preview = [item.to_dict() for item in predictions[:5]]
    print(json.dumps({"summary": summary, "top_preview": top_preview}, indent=2))
    for name, path in outputs.items():
        print(f"{name}: {path}")


def _run_merge(args) -> None:
    shard_paths = sorted(args.shards_dir.glob("shard_*/screened_candidates.json"))
    if not shard_paths:
        raise SystemExit(f"No shard outputs found under {args.shards_dir}")

    predictions: list[GNoMEPrediction] = []
    shard_summaries: list[dict[str, object]] = []
    for path in shard_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        shard_summaries.append(payload["summary"])
        predictions.extend(GNoMEPrediction(**row) for row in payload["predictions"])

    predictions.sort(key=lambda item: item.score, reverse=True)
    first_filters = shard_summaries[0]["filters"]
    config = GNoMEScreeningConfig(
        run_dir=args.run_dir,
        summary_csv=args.summary_csv,
        cif_zip=args.cif_zip,
        output_dir=args.output_dir,
        required_elements=tuple(first_filters["required_elements"]),
        allowed_elements=tuple(first_filters["allowed_elements"]),
        max_sites=int(first_filters["max_sites"]),
        max_elements=int(first_filters["max_elements"]),
        top_k=args.top_k,
        report_examples=args.report_examples,
    )
    summary = {
        "source_run": str(args.run_dir),
        "summary_csv": str(args.summary_csv),
        "cif_zip": str(args.cif_zip),
        "device": "merged",
        "filters": {
            **first_filters,
            "shard_index": None,
            "num_shards": len(shard_paths),
        },
        "screened_rows": int(sum(int(item["screened_rows"]) for item in shard_summaries)),
        "successful_predictions": int(sum(int(item["successful_predictions"]) for item in shard_summaries)),
        "skipped_structures": int(sum(int(item["skipped_structures"]) for item in shard_summaries)),
        "shard_dirs": [str(path.parent) for path in shard_paths],
    }
    outputs = write_gnome_report(predictions=predictions, config=config, summary=summary)
    print(json.dumps({"summary": summary, "outputs": {key: str(value) for key, value in outputs.items()}}, indent=2))


def main() -> None:
    args = _build_screen_parser().parse_args()
    if args.command == "merge":
        _run_merge(args)
    else:
        _run_screen(args)


if __name__ == "__main__":
    main()
