# Fe6Co2Ge — Tier 2/3 (force-theorem MAE on relaxed cell, k-converged) result summary

> **Not confirmed.** The later self-consistent SOC check (Tier 4) gave a near-zero anisotropy.
> The numbers below are correct force-theorem outputs, but they are not evidence of a hard magnet.
> See [docs/RESULTS.md](../../docs/RESULTS.md).


**Run:** `validation/fe6co2ge_tier2/`
**Final job:** `3197978` (k-convergence sweep), `COMPLETED`, 2026-05-29 19:18 CEST
**Precursor jobs:** SCF converged in `3197634` (resumed from `.EXIT` checkpoint of `3182375`/`3193021`)
**Compute:** LUNARC cosmos, 48 cores (AMD EPYC 7413), pure MPI (`OMP_NUM_THREADS=1`)

## Headline result

**MAE = E[100] − E[001] = +18.01 meV/cell = +29.25 MJ/m³, easy axis [001]**, on the
**DFT-relaxed** cell, **k-converged** in the force-theorem NSCF mesh.

This supersedes the previous **+10.4 meV/cell (15.9 MJ/m³)** figure, which was computed on the
**unrelaxed** as-screened GNoME geometry. Relaxation (a ~2 % linear / ~6 % volume contraction,
Tier 1) raised the MAE by ~73 % — consistent with the known lattice-sensitivity of 3d
magnetocrystalline anisotropy.

## k-point convergence of the force-theorem MAE

NSCF force-theorem k-mesh varied while holding the converged 8×8×6 SCF charge density fixed
(standard MAE convergence practice; the force-theorem/SOC band-energy difference is the dominant
sensitivity).

| NSCF k-mesh | eband[001] (eV) | eband[100] (eV) | MAE (meV/cell) | MAE (MJ/m³) |
|---|---|---|---|---|
| 8×8×6   | −1697.580611 | −1697.562568 | +18.044 | +29.30 |
| 12×12×8 | −1697.570800 | −1697.552788 | +18.012 | +29.25 |
| 16×16×12 | −1697.569676 | −1697.551665 | +18.012 | +29.25 |

Converged to **< 0.04 meV/cell** between 8×8×6 and 16×16×12; the 12×12×8 and 16×16×12 points are
identical to 4 decimal places. The result is fully k-converged.

(Reference conversion at the relaxed volume V = 98.67466 Å³: 1 meV/cell = 1.624 MJ/m³. The
unrelaxed paper used V = 104.77 Å³ → 1.529 MJ/m³.)

## Method

- Quantum ESPRESSO 7.4.1, **PBEsol**, PSlibrary pseudopotentials
- **SCF** (scalar-relativistic, USPP): `ecutwfc=75`, `ecutrho=600`, MV smearing `degauss=0.02`,
  `conv_thr=1e-9`, 8×8×6 k-mesh on the relaxed cell → converged FM charge density,
  total magnetization 16.95 μB/cell (1.88 μB/atom)
- **NSCF force-theorem MAE** (`lforcet=.true.`, `noncolin`, `lspinorb`, fully relativistic USPP,
  `nosym`/`noinv`): non-self-consistent SOC band energies for magnetization along [001]
  (`angle1=0`) and [100] (`angle1=90`), starting from the SCF charge density; MAE = eband[100] −
  eband[001]
- 48 MPI tasks, 12 k-pools, `OMP_NUM_THREADS=1` (pure MPI — see QE_NOTES "Thread oversubscription")

## Comparison to benchmark hard magnets

| Material | K₁ (MJ/m³) |
|---|---|
| **Fe₆Co₂Ge (this work, relaxed, k-converged force-theorem)** | **+29.25** |
| SmCo₅ | ~17.2 |
| Nd₂Fe₁₄B | ~4.9 |

The relaxed, k-converged value now **exceeds** SmCo₅. This is a strong claim for a rare-earth-free
compound and must be presented with the caveats below.

## Caveats / what is still outstanding

1. **Force-theorem, not self-consistent SOC.** The force theorem can over- or under-estimate MAE;
   for 3d systems it usually agrees with self-consistent SOC within ~10–20 %, but a number this
   large warrants the **Tier 4** self-consistent SOC total-energy cross-check before it is the
   final headline K₁.
2. **SCF k-mesh fixed at 8×8×6.** The NSCF/force-theorem mesh is converged; the underlying SCF
   charge density was computed at 8×8×6. The dominant MAE sensitivity is the NSCF mesh (converged
   here), but a fully rigorous study would also confirm SCF-mesh insensitivity.
3. **T_c still composition-extrapolated.** Structure-specific T_c (Tier 5: exchange couplings +
   Monte Carlo) remains future work.

## Files

- `scf_k08.in` / `scf_k08.out` — relaxed-cell SCF (charge density source)
- `nscf_{001,100}_k08.in`, `nscf_{001,100}_k12.in`, `nscf_{001,100}_k16.in` — force-theorem NSCFs
- `tier2_sweep.slurm` — k-convergence sweep (thread-capped, restart-aware, filtered sync)
- **Canonical numbers live in the SLURM log** `logs/fe6co2ge-t2-sweep-3197978.out` MAE SUMMARY
  block. NB: `nscf_100_k12.out` and `nscf_100_k16.out` were truncated on /home during a
  quota-filling final sync (the `wfc*.dat` exclude bug, since fixed in QE_NOTES); their band
  energies are preserved in that log.

## Next tiers

- **Tier 4** — self-consistent SOC MAE cross-check on the relaxed cell (two full SOC SCFs, [001] vs
  [100]); validates the +29.25 MJ/m³ force-theorem number
- **Tier 5** — exchange couplings + Monte Carlo for a structure-specific T_c
