# Fe6Co2Ge — Tier 1 (vc-relax) result summary

**Run:** `validation/fe6co2ge_relax/`
**Final job:** `3163032` (restart of `3155526`), terminated cleanly
**Date converged:** 2026-05-26 11:47 CEST
**Wall time:** ~46 hours combined (23h 44m first job + 23h 37m restart)
**Compute:** LUNARC cosmos, lu48/hep, 48 cores (AMD EPYC 7413)

## Convergence

```
bfgs converged in 9 SCF cycles and 8 BFGS steps
criteria met:
  energy   < 1.0e-5  Ry        ✓
  force    < 1.0e-4  Ry/Bohr   ✓  (final 5.1e-5)
  cell     < 1.0e-1  kbar      ✓  (final pressure 0.02 kbar)
```

## Method (matches the original MAE-workflow settings)

- Quantum ESPRESSO 7.4.1, **PBEsol**, USPP (PSlibrary `pbesol-spn-rrkjus_psl.1.0.0` for Fe / Ge and `0.3.1` for Co)
- `ecutwfc = 75 Ry`, `ecutrho = 600 Ry`
- Marzari-Vanderbilt cold smearing, `degauss = 0.02 Ry`
- `conv_thr = 1e-8`
- BFGS for both ionic + cell (`cell_dofree = 'all'`, `press = 0.0`)
- 6 × 6 × 4 k-point mesh (47 IBZ points)
- 48 MPI tasks, 12 k-pools (4 cores / pool), `disk_io = 'high'` for restartability

## Result: starting (GNoME ML-relaxed) vs DFT-relaxed

| Quantity | GNoME (starting) | DFT-relaxed | Δ |
|---|---|---|---|
| `a = b`           | 4.0267 Å          | **3.94581 Å**   | **−2.01 %** |
| `c`               | 7.4613 Å          | **7.31803 Å**   | **−1.92 %** |
| `γ`               | 120°              | 120°            | (preserved) |
| Volume            | 104.77 Å³         | **98.675 Å³**   | **−5.83 %** |
| Density           | (n/a)             | 8.844 g/cm³     | |
| Final enthalpy    | (n/a)             | −2254.5766 Ry   | |
| Total magnetization (unrelaxed SCF) | 17.30 μB/cell (1.92 μB/atom) | **17.01 μB/cell (1.89 μB/atom)** | **−1.7 %** |
| Absolute magnetization (unrelaxed)  | (~18.72)          | **18.05 μB/cell (2.01 μB/atom)** | |
| Pressure          | (not measured)    | **0.02 kbar**   | |

**Key takeaway:** the GNoME ML-relaxed cell is **systematically too large by ~2 % in linear dimensions** (~6 % in volume) relative to a converged DFT optimum at this level of theory. Site positions remained essentially at the P3m1 Wyckoff sites — the relaxation is dominated by uniform cell contraction, not by atomic rearrangement.

## Final relaxed structure (canonical, for downstream tiers)

```
CELL_PARAMETERS (angstrom)
   3.945814424   0.000000006   0.000000000
  -1.972906942   3.417235680   0.000005525
   0.000000000   0.000011944   7.318027816

ATOMIC_POSITIONS (crystal)
Fe   -0.0000007655   -0.0000015310    0.9953624688
Fe    0.0000005177    0.0000010353    0.3348651547
Fe    0.6666667020    0.3333344040    0.4490261684
Fe    0.3333334684    0.6666669368    0.5549564731
Fe   -0.0000001671   -0.0000003343    0.6681010063
Fe    0.3333323728    0.6666647456    0.8886253117
Co    0.3333335281    0.6666670561    0.2252484946
Co    0.6666655544    0.3333321088    0.7737908404
Ge    0.6666657893    0.3333325787    0.1100210819
```

Saved verbatim in `relaxed_structure.txt`.

## Force history across all 8 BFGS steps

| Step | Total force (Ry/Bohr) | Note |
|---|---|---|
| 1 | 6.39 × 10⁻³ | (job 3155526) |
| 2 | 4.87 × 10⁻³ | |
| 3 | 2.69 × 10⁻³ | |
| 4 | 6.53 × 10⁻⁴ | (resumed in job 3163032) |
| 5 | 4.21 × 10⁻⁴ | |
| 6 | 3.35 × 10⁻⁴ | |
| 7 | 1.40 × 10⁻⁴ | |
| 8 | **5.1 × 10⁻⁵** | ✓ below 1e-4 target |

## Implications for the paper

1. The previously reported MAE of **+10.4 meV/cell (15.9 MJ/m³)** along [001] was computed on the **unrelaxed GNoME geometry**. With a ~2 % linear contraction now confirmed at the DFT level, **the MAE will change** — magnetocrystalline anisotropy in 3d transition-metal systems is famously sensitive to lattice parameters (cf. FeCo's K₁ swing under c/a distortion).
2. The relaxed magnetization (1.89 μB/atom) is slightly suppressed vs. unrelaxed (1.92 μB/atom) — consistent with the cell contraction (smaller volume → tighter d-band → reduced moment).
3. Both the GNN prediction (1.98 μB/atom) and the unrelaxed-DFT value (1.92) remain in close agreement with this fully-relaxed result (1.89). The screening pipeline's moment estimate is preserved.
4. P3m1 symmetry is preserved, so the layered Fe / Co / Ge stacking along *c* that motivated the uniaxial-anisotropy hypothesis is intact.

## Next tiers

- **Tier 2** — k-point + ecutwfc convergence study on the relaxed structure (sweep 6×6×4 → 12×12×8; 70 → 100 Ry)
- **Tier 3** — force-theorem MAE *recomputed* on the relaxed structure (replaces the unrelaxed `+10.4 meV/cell` headline)
- **Tier 4** — self-consistent SOC MAE cross-check on the relaxed structure
- **Tier 5** — exchange couplings + Monte Carlo for a structure-specific T_c estimate

## Files

- `vc_relax.in` — input (PSlibrary PBEsol USPP, 75/600 Ry, 6×6×4)
- `vc_relax.slurm` — SLURM submission (with auto-restart, sync filter, max_seconds=85000)
- `vc_relax.out` — full ~935 KB QE output (all 9 SCF cycles)
- `relaxed_structure.txt` — bare canonical relaxed geometry
- `pseudo/` → symlink to `../fe6co2ge_mae_qe/pseudo/`
