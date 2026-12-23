# Results

The reference for every number in this project. If another file disagrees, trust this one or fix it.

## Dataset

198,627 records from Materials Project (164,946), JARVIS (33,224) and MAGNDATA (457).
58 were skipped when building graphs, leaving 198,569.

| Ordering | NM | FM | FiM | AFM |
|---|---|---|---|---|
| Graphs | 99,624 | 51,452 | 11,164 | 3,107 |

Structure-matched transition temperatures cover only 0.24% of records.

Source: `data/raw/magnetic_unified.manifest.json`, `runs/full_clean_v2_uncertainty_ordering/metrics.json`

## Model

Held-out test split: 19,857 graphs, random 80/10/10.

| Metric | Value |
|---|---|
| Ordering accuracy | 0.8752 |
| Ordering macro-F1 | 0.6876 |
| F1 by class: NM / FM / FiM / AFM | 0.954 / 0.817 / 0.644 / 0.336 |
| Magnetic vs nonmagnetic accuracy | 0.9426 |
| Energy above hull MAE | 0.0395 eV/atom |
| Formation energy MAE | 0.0670 eV/atom |
| Band gap MAE | 0.2022 eV |
| Moment MAE | 0.0529 μB/atom |
| Transition temperature MAE | 63.3 K (RMSE 109.9 K) |

The mean Tc label is only 93 K, so treat predicted Tc values as rough ranking signals.

Source: `runs/full_clean_v2_uncertainty_ordering/metrics.json`

## Screening

| | March run | Full run (paper) |
|---|---|---|
| Structures | 406,873 | 554,054 |
| Filter | 17 magnetic elements, up to 40 sites | none |
| NM / FM | 250,338 / 94,611 | 370,501 / 118,369 |
| FiM / AFM | 55,430 / 6,494 | 58,509 / 6,675 |

The full run's strict funnel leaves 319 candidates, or 285 after removing cubic ones. The 1,279 figure in
older notes comes from the March run with looser filters. Do not mix the two.

Source: March, `runs/gnome_screen_full_clean_v2_uncertainty_ordering_merged/summary.json`.
Full, `paper/screening.tex` (raw output missing).

## DFT ground states

Quick runs on unrelaxed cells, 60 Ry cutoff.

| Candidate | Predicted | DFT | NM − FM | Moment, predicted / DFT |
|---|---|---|---|---|
| Fe2Co | FM | FM | 558.1 meV/atom | 2.56 / 2.34 μB/atom |
| VFe15 | FiM | FM and FiM degenerate, ferrimagnetic moments | 386.9 meV/atom | 2.29 / 1.93 μB/atom |
| Fe6Co2Ge | FM | FM (FiM did not converge) | 422.9 meV/atom | 1.98 / 1.92 μB/atom |

Fe6Co2Ge FiM − FM is about 244.1 meV/atom from the last FiM energy. Older notes say 244.72, which does not
match the listed energies.

Source: [validation/qe_smoke/RESULT.md](../validation/qe_smoke/RESULT.md)

## Fe6Co2Ge relaxation

| | GNoME | Relaxed |
|---|---|---|
| a | 4.0267 Å | 3.9458 Å |
| c | 7.4613 Å | 7.3180 Å |
| Volume | 104.77 Å³ | 98.67 Å³ |
| Moment | 1.92 μB/atom | 1.89 μB/atom |

Source: [validation/fe6co2ge_relax/RESULT.md](../validation/fe6co2ge_relax/RESULT.md)

## Fe6Co2Ge anisotropy

Energy along [100] minus energy along [001].

| Method | Cell | Value | Standing |
|---|---|---|---|
| Force theorem | unrelaxed | +10.41 meV/cell, 15.9 MJ/m³ | Superseded |
| Force theorem, k-converged | relaxed | +18.01 meV/cell, 29.25 MJ/m³ | Not confirmed |
| Self-consistent SOC | relaxed | at most about 0.4 MJ/m³, sign unclear | Current best, raw output missing |

**Say:** "A force-theorem estimate was large but was not reproduced self-consistently, so the anisotropy is
unconfirmed." **Do not say** that Fe6Co2Ge is a strong or hard magnet.

Source: [fe6co2ge_mae_qe](../validation/fe6co2ge_mae_qe/RESULT.md),
[fe6co2ge_tier2](../validation/fe6co2ge_tier2/RESULT.md), `paper/validation.tex`
