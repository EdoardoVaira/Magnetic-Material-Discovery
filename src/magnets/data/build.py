"""CLI: build the unified magnetic dataset. Run with `python -m magnets.data.build`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from magnets.data.merge import finalize_records, merge_records
from magnets.data.records import load_records, summarize_materials_dataset, write_records
from magnets.data.sources import (
    _NEMAD_GITHUB_URLS,
    _download_and_extract_jarvis,
    _download_file,
    download_magndata_records,
    download_materials_project_masked_records,
    load_cif_tc_records,
    load_jarvis_records,
)
from magnets.data.temperatures import (
    clean_transition_temperatures,
    enrich_with_transition_temperatures,
    load_curie_neel_lookup,
)


def _build_download_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a unified magnetic materials dataset from multiple sources."
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--min-sites", type=int, default=1)
    parser.add_argument("--max-sites", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)

    # Materials Project options
    mp = parser.add_argument_group("Materials Project")
    mp.add_argument(
        "--base-jsonl",
        type=Path,
        default=None,
        help="Use an existing JSONL as the base instead of downloading from MP.",
    )
    mp.add_argument("--api-key", type=str, default=None)
    mp.add_argument("--chunk-size", type=int, default=500)
    mp.add_argument("--num-chunks", type=int, default=120)
    mp.add_argument(
        "--full-mp",
        action="store_true",
        help="Download all qualifying MP summary records instead of stopping after num_chunks.",
    )
    mp.add_argument("--max-energy-above-hull", type=float, default=None)
    mp.add_argument("--exclude-theoretical", action="store_true")
    mp.add_argument("--include-site-moments", action=argparse.BooleanOptionalAction, default=True)
    mp.add_argument("--magnetism-chunk-size", type=int, default=1000)

    # External Curie/Neel temperature data
    tc = parser.add_argument_group("Curie/Neel temperature enrichment")
    tc.add_argument(
        "--curie-csv",
        type=Path,
        nargs="*",
        default=None,
        help="CSV/JSON files with Curie temperature data (auto-detected columns).",
    )
    tc.add_argument(
        "--neel-csv",
        type=Path,
        nargs="*",
        default=None,
        help="CSV/JSON files with Neel temperature data (auto-detected columns).",
    )
    tc.add_argument(
        "--magnetic-csv",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "General magnetic-property CSV/JSON files with formula/material_name and "
            "Curie/Neel columns (for example NEMAD exports)."
        ),
    )
    tc.add_argument(
        "--allow-formula-tc-enrichment",
        action="store_true",
        help=(
            "Attach formula-matched Tc/TN as hint metadata. Disabled by default because "
            "polymorph mismatch makes these values noisy."
        ),
    )
    tc.add_argument(
        "--download-nemad-github",
        action="store_true",
        help=(
            "Download the published NEMAD GitHub FM/AFM transition-temperature CSVs "
            "and include them in the formula-matched Tc/TN hint overlay."
        ),
    )
    tc.add_argument(
        "--nemad-download-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory where downloaded NEMAD GitHub CSVs should be stored.",
    )

    # JARVIS-DFT
    jarvis = parser.add_argument_group("JARVIS-DFT")
    jarvis.add_argument(
        "--jarvis-json",
        type=Path,
        default=None,
        help="Path to JARVIS-DFT 3D JSON file (jdft_3d.json).",
    )
    jarvis.add_argument(
        "--download-jarvis",
        action="store_true",
        help="Download the latest public JARVIS jdft_3d JSON from Figshare.",
    )
    jarvis.add_argument(
        "--jarvis-download-dir",
        type=Path,
        default=Path("data/raw/sources"),
        help="Directory where downloaded JARVIS files should be stored.",
    )

    # CIF + Tc datasets (NEMAD+ICSD, MAGNDATA, etc.)
    cif = parser.add_argument_group("CIF + Tc datasets")
    cif.add_argument(
        "--cif-tc-dir",
        type=Path,
        default=None,
        help="Directory of CIF files with associated Tc/TN labels.",
    )
    cif.add_argument(
        "--cif-tc-labels",
        type=Path,
        default=None,
        help="CSV/JSON file mapping CIF filenames to Tc/TN values.",
    )
    cif.add_argument(
        "--download-magndata",
        action="store_true",
        help="Download and ingest trusted structure-resolved Tc/TN records from MAGNDATA.",
    )
    cif.add_argument(
        "--magndata-dir",
        type=Path,
        default=Path("data/raw/sources/magndata"),
        help="Directory used to cache downloaded MAGNDATA entry pages and mcif files.",
    )
    cif.add_argument(
        "--magndata-seed-index",
        type=str,
        default="1.52",
        help="MAGNDATA entry index used as the crawl seed.",
    )
    cif.add_argument(
        "--magndata-max-entries",
        type=int,
        default=250,
        help="Maximum number of MAGNDATA entries to crawl in one run.",
    )

    parser.add_argument(
        "--download-all-public-sources",
        action="store_true",
        help=(
            "Download the supported public sources automatically: JARVIS, NEMAD GitHub "
            "tables, and MAGNDATA. Formula-based Tc/TN hint enrichment is enabled too."
        ),
    )

    return parser


def download_dataset() -> None:
    args = _build_download_parser().parse_args()

    output = args.output or Path("data/raw/magnetic_unified.jsonl")
    if args.download_all_public_sources:
        args.download_jarvis = True
        args.download_nemad_github = True
        args.download_magndata = True
        args.allow_formula_tc_enrichment = True
    mp_num_chunks = None if args.full_mp else args.num_chunks

    # 1. Load or download Materials Project (backbone)
    if args.base_jsonl is not None:
        print("=" * 60)
        print(f"Step 1: Loading base records from {args.base_jsonl}...")
        print("=" * 60)
        records = load_records(args.base_jsonl)
        print(f"  -> {len(records)} records from {args.base_jsonl}")
    else:
        print("=" * 60)
        print("Step 1: Downloading from Materials Project...")
        print("=" * 60)
        records = download_materials_project_masked_records(
            api_key=args.api_key,
            chunk_size=args.chunk_size,
            num_chunks=mp_num_chunks,
            min_sites=args.min_sites,
            max_sites=args.max_sites,
            max_energy_above_hull=args.max_energy_above_hull,
            exclude_theoretical=args.exclude_theoretical,
            include_site_moments=args.include_site_moments,
            magnetism_chunk_size=args.magnetism_chunk_size,
        )
        print(f"  -> {len(records)} records from Materials Project")

    # 2. Merge JARVIS-DFT records (adds materials not in MP)
    jarvis_json_path = args.jarvis_json
    if args.download_jarvis:
        print("=" * 60)
        print("Step 2a: Downloading JARVIS-DFT...")
        print("=" * 60)
        jarvis_json_path = _download_and_extract_jarvis(args.jarvis_download_dir)

    if jarvis_json_path is not None:
        print("=" * 60)
        print("Step 2: Loading JARVIS-DFT data...")
        print("=" * 60)
        jarvis_records = load_jarvis_records(
            jarvis_json_path,
            min_sites=args.min_sites,
            max_sites=args.max_sites,
        )
        records = merge_records(records, jarvis_records)

    # 3. Merge CIF + Tc datasets (NEMAD+ICSD, etc.)
    if args.cif_tc_dir is not None and args.cif_tc_labels is not None:
        print("=" * 60)
        print("Step 3: Loading CIF + Tc dataset...")
        print("=" * 60)
        cif_records = load_cif_tc_records(
            args.cif_tc_dir,
            args.cif_tc_labels,
            min_sites=args.min_sites,
            max_sites=args.max_sites,
        )
        records = merge_records(records, cif_records)

    if args.download_magndata:
        print("=" * 60)
        print("Step 3b: Downloading MAGNDATA records...")
        print("=" * 60)
        magndata_records = download_magndata_records(
            args.magndata_dir,
            seed_index=args.magndata_seed_index,
            max_entries=args.magndata_max_entries,
            min_sites=args.min_sites,
            max_sites=args.max_sites,
        )
        records = merge_records(records, magndata_records)

    # 4. Enrich with Curie/Neel temperature data (formula matching)
    tc_files: list[Path] = []
    if args.curie_csv:
        tc_files.extend(args.curie_csv)
    if args.neel_csv:
        tc_files.extend(args.neel_csv)
    if args.magnetic_csv:
        tc_files.extend(args.magnetic_csv)
    if args.download_nemad_github:
        print("=" * 60)
        print("Step 4a: Downloading published NEMAD GitHub datasets...")
        print("=" * 60)
        for name, url in _NEMAD_GITHUB_URLS.items():
            dest = args.nemad_download_dir / f"{name}.csv"
            tc_files.append(_download_file(url, dest, desc=name))

    if tc_files:
        print("=" * 60)
        print("Step 4: Enriching with Curie/Neel temperature data...")
        print("=" * 60)
        tc_lookup = load_curie_neel_lookup(*tc_files)
        if args.allow_formula_tc_enrichment:
            records = enrich_with_transition_temperatures(
                records,
                tc_lookup,
                match_strategy="formula_only",
            )
        else:
            print(
                "Skipping formula-only Tc/TN enrichment by default. "
                "Use --allow-formula-tc-enrichment to enable this noisier overlay."
            )

    # 5. Clean contradictory Tc labels (NM materials, zero-moment materials)
    records = clean_transition_temperatures(records)
    records = finalize_records(records)

    # 6. Filter: keep only records with at least one supervised label
    records = [r for r in records if r.has_any_label]
    print(f"\nFinal dataset: {len(records)} records with at least one label")

    # Write output
    write_records(output, records)

    summary = summarize_materials_dataset(records).to_dict()
    manifest_path = args.manifest or output.with_suffix(".manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved {len(records)} records to {output}")
    print(f"Saved manifest to {manifest_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    download_dataset()
