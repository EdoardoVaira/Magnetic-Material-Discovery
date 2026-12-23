# Project Results Summary

Date: 2026-03-29

This note freezes the main project results so bulky cluster scratch data can be deleted without losing the scientific record.

## 1. Unified Magnetic Dataset

- Raw merged manifest: `198,627` materials
- Sources:
  - `Materials Project`: `164,946`
  - `JARVIS`: `33,224`
  - `MAGNDATA`: `457`
- Graph dataset used for training: `198,569` graphs
- Ordering label counts:
  - `NM`: `99,624`
  - `FM`: `51,452`
  - `FiM`: `11,164`
  - `AFM`: `3,107`
- Label coverage:
  - `energy_above_hull`: `99.77%`
  - `formation_energy`: `99.77%`
  - `band_gap`: `99.77%`
  - `moment_per_atom`: `99.37%`
  - `ordering`: `83.27%`
  - `site_moments`: `82.05%`
  - `transition_temperature`: `0.24%`

Main files:
- `data/raw/magnetic_unified.manifest.json`
- `dataset.py`

## 2. Trained Model

Main run:
- `runs/full_clean_v2_uncertainty_ordering`

Architecture:
- periodic multitask crystal GNN
- `5` message-passing layers
- `hidden_dim = 192`
- `vector_dim = 64`
- scalar/vector equivariant backbone
- masked multitask losses

Train / val / test split:
- train: `158,855`
- val: `19,857`
- test: `19,857`

Test performance:
- ordering accuracy: `0.8752`
- ordering macro-F1: `0.6876`
- magnetic accuracy: `0.9426`
- `E_hull` MAE: `0.0395 eV/atom`
- formation energy MAE: `0.0670 eV/atom`
- band gap MAE: `0.2022 eV`
- moment MAE: `0.0529 μB/atom`
- transition temperature MAE: `63.34 K`

Main files:
- `runs/full_clean_v2_uncertainty_ordering/metrics.json`
- `runs/full_clean_v2_uncertainty_ordering/best_model.pt`

## 3. GNoME Screening

Main run:
- `runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged`

Scale:
- screened rows: `406,873`
- successful predictions: `406,873`
- skipped structures: `0`

Predicted ordering counts:
- `NM`: `250,338`
- `FM`: `94,611`
- `FiM`: `55,430`
- `AFM`: `6,494`

Filtered candidate counts:
- `FM/FiM` candidates: `150,041`
- rare-earth-free candidates: `50,832`
- stable candidates below `0.05 eV/atom`: `394,570`
- room-temperature-magnet-like candidates: `1,279`

Key shortlisted low-cost candidates:
- `VFe15`
- `Fe2Co`
- `Fe6Co2Ge`
- `TiMn3Co4`
- `Mn2GaCo4Si`

Main files:
- `runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/summary.json`
- `runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/top30_low_cost.csv`
- `runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/top30_no_rare_earth.csv`
- `runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/top30_overall.csv`

## 4. Quick DFT Validation

Summary file:
- `validation/DFT_validation_summary.md`

### Fe2Co

- predicted ordering: `FM`
- DFT ordering: `FM < FiM < NM`
- `FiM - FM = 240.90 meV/atom`
- `NM - FM = 558.10 meV/atom`
- final `FM` moment: `14.01 μB/cell`
- moment scale: `2.335 μB/atom`

### VFe15

- predicted ordering: `FiM`
- DFT result: `FM` and `FiM` nearly degenerate
- `FM - FiM = 0.0035 meV/atom` in favor of `FM`
- `NM - FM = 386.94 meV/atom`
- physically meaningful local-moment pattern is ferrimagnetic
- final moment scale: about `1.93 μB/atom`

### Fe6Co2Ge

- predicted ordering: `FM`
- DFT `FM` converged cleanly
- `FM` energy: `-2705.30954958 Ry`
- `NM` energy: `-2705.02977892 Ry`
- non-converged `FiM` last energy: `-2705.14807981 Ry`
- `NM - FM = 422.94 meV/atom`
- non-converged `FiM - FM ≈ 244.72 meV/atom`
- final `FM` magnetization: `17.30 μB/cell`
- moment scale: about `1.92 μB/atom`

## 5. Fe6Co2Ge MAE Result

Frozen result note:
- `validation/fe6co2ge_mae_qe/Fe6Co2Ge_result_summary_2026-03-27.md`

Final force-theorem outputs on cluster:
- `~/Edo/Magnets/validation/fe6co2ge_mae_qe/ft_nscf_100_resume4.out`
- `~/Edo/Magnets/validation/fe6co2ge_mae_qe/ft_nscf_001_long.out`

Exact final band energies:
- `[100]`: `-1877.5428032682614 eV`
- `[001]`: `-1877.5532175695848 eV`

MAE:
- `E[100] - E[001] = +0.010414301323407926 eV/cell`
- `= +10.414301323407926 meV/cell`
- `= +15.9259933151 MJ/m^3`

Interpretation:
- sign is favorable
- `[001]` is lower than `[100]`
- easy axis is along `[001]`
- first-pass result is extremely strong
- safe wording: `Fe6Co2Ge` is a strong rare-earth-free permanent-magnet candidate pending tighter confirmation

## 6. Files That Matter

Keep these small files:
- all `.in` input files under `validation/`
- `validation/DFT_validation_summary.md`
- `validation/fe6co2ge_mae_qe/Fe6Co2Ge_result_summary_2026-03-27.md`
- final `.out` files for the successful QE runs:
  - `ft_scf_fm.out`
  - `ft_nscf_100_resume4.out`
  - `ft_nscf_001_long.out`
  - plus the small smoke / validation `.out` files if desired

Bulky files that are usually safe to delete once results are frozen:
- QE scratch wavefunctions and `.save` trees under `validation/fe6co2ge_mae_qe/tmp/`
- old backup directories under `validation/fe6co2ge_mae_qe/backups/`

The scientific results are contained in the summary notes and final `.out` files, not in the huge scratch wavefunction directories.
