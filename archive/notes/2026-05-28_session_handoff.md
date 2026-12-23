# Session handoff — Fe6Co2Ge DFT + arXiv paper

Read this first if you're picking up from a fresh chat. It captures the current state of:
the arXiv paper (and what's in it), the multi-tier DFT campaign on Fe$_6$Co$_2$Ge, the
cluster layout, what's running, and what to do next.

For QE / SLURM how-to (mistakes already made, restart machinery, pseudopotential choice,
parallelization rules, etc.), read `validation/QE_NOTES.md` — that file is the runtime
manual.

---

## Objective

Two parallel tracks:

1. **Polish an arXiv paper** describing the magnetic-materials screening pipeline
   (unified dataset → multitask GNN → GNoME screening → DFT validation → Fe$_6$Co$_2$Ge
   lead). Draft lives in `paper/` and compiles to a ~26-page PDF.

2. **Tighten the Fe$_6$Co$_2$Ge MAE claim** from "first-pass force-theorem scout
   on as-screened GNoME geometry" (the current `15.9~MJ/m^3` figure in the paper) to
   publication-grade, via a multi-tier DFT campaign on the LUNARC cosmos cluster.

When the headline MAE number gets updated, several places in the paper
(`abstract.tex`, `introduction.tex`, `validation.tex`, `conclusion.tex`) need a
coordinated edit.

---

## The paper

Lives in `paper/` on the laptop. `make` builds it (or `latexmk -pdf main.tex`).
Pulls figures from `paper/figures/` (`pipeline.pdf`, etc.) and `docs/results_slide/`.

### Section files
- `abstract.tex` — current headline still mentions `15.9 MJ/m^3`
- `introduction.tex` — same
- `related_work.tex` — covered
- `dataset.tex` — covered
- `model.tex` — covered (5.1M params, multitask GNN)
- `screening.tex` — 406,873 → 1,279 funnel, low-cost shortlist
- `validation.tex` — DFT validation; **today we added a new "Structural Relaxation"
  subsection** (`\label{sec:fe6co2ge_relax}`) reporting the vc-relax result
- `discussion.tex` — today's edits: First-pass MAE limitation softened, roadmap
  marks item 1 (relaxation) as done
- `conclusion.tex` — still has the as-screened MAE number

### Headline numbers used across the paper (current values)
- 198,569 crystal graphs in the unified dataset
- 5.1 M model parameters, 7 heads
- 87.5% ordering accuracy / macro-F1 0.688 / 94.3% mag-vs-nonmag
- 0.040 eV/atom hull MAE, 0.053 μB/atom moment MAE
- 406,873 GNoME-derived candidates screened
- 1,279 room-temp-magnet-like shortlist
- Fe$_6$Co$_2$Ge: trigonal P3m1, 9 atoms, **DFT moment 1.92 μB/atom** (unrelaxed) /
  **1.89 μB/atom** (relaxed)
- **MAE = +10.4 meV/cell = 15.9 MJ/m³, easy axis [001]** ← on **unrelaxed** geometry;
  being recomputed (see Tier 2 below)

### Today's paper edits (already in repo)
Surgical edits to reflect Tier 1 (vc-relax) being done:
1. `validation.tex`: new subsection "Structural Relaxation" with as-screened vs
   relaxed table; final paragraph of "First-Pass MAE" softened from "without further
   relaxation" → "relaxation has subsequently been carried out; recomputation in
   progress"
2. `discussion.tex`: "First-pass MAE" limitation bullet updated to note relaxation is
   done; "Publication-grade roadmap" item 1 marked *(done)* with cross-ref, new
   item 3 added (MAE on relaxed geometry, in progress)
3. `abstract.tex` / `conclusion.tex` — **not changed yet**, still quote
   `15.9 MJ/m^3`. Will need updating once Tier 2 produces the recomputed number.

---

## The 5-tier DFT campaign

Plan (original spec, with current status):

| # | Tier | Status | What it produces |
|---|---|---|---|
| 1 | **vc-relax** (full structural relaxation) | ✅ **DONE** | Relaxed P3m1 cell, ~2% contraction, moment 1.89 μB/atom |
| 2 | **k-point + cutoff convergence study** | 🔄 **IN PROGRESS** (Phase 0 running) | A converged MAE value on the relaxed cell |
| 3 | **MAE on relaxed cell (force theorem)** | 🔄 produced as a byproduct of Tier 2 Phase 0 | The new headline number to replace 15.9 MJ/m³ |
| 4 | **Self-consistent SOC cross-check** | not started | Validates the force-theorem approximation |
| 5 | **Exchange couplings + Monte Carlo for $T_c$** | not started | Structure-specific T_c estimate |

(Note: the original 5-tier spec from the user combined tier 2 + tier 3; in practice
Tier 2 here is "the k-point convergence sweep" and Tier 3 is "MAE on the relaxed
cell using the converged settings".)

### Tier 1: vc-relax — DONE
- **Location:** `validation/fe6co2ge_relax/` (both on cluster and local)
- **Result summary:** `validation/fe6co2ge_relax/Fe6Co2Ge_relax_result_summary_2026-05-26.md`
- **Bare structure file:** `validation/fe6co2ge_relax/relaxed_structure.txt`
- **Final jobs:** 3155526 + restart 3163032, total wall ~46 h
- **Headline result:**
  - a: 4.0267 → **3.94581 Å** (−2.01%)
  - c: 7.4613 → **7.31803 Å** (−1.92%)
  - V: 104.77 → **98.675 Å³** (−5.83%)
  - P3m1 symmetry preserved; atoms remain on Wyckoff 1a/1b/1c
  - Total mag: 17.30 → 17.01 μB/cell (−1.7%); per atom 1.92 → 1.89 μB
  - Final enthalpy: −2254.5766 Ry
  - All three convergence criteria met (`|F| < 1e-4` ✓, `|P| < 0.1 kbar` ✓,
    `|ΔE| < 1e-5 Ry` ✓)
- **Method:** PBEsol PSlibrary USPP, `ecutwfc=75 Ry`, `ecutrho=600`, `mv smearing
  degauss=0.02`, 6×6×4 k-mesh, BFGS (atoms + cell, `cell_dofree='all'`)

### Tier 2 / Tier 3 hybrid: SCF + force-theorem MAE on relaxed cell — IN PROGRESS
- **Location:** `validation/fe6co2ge_tier2/`
- **Current job:** `3182375` running on cx07 (as of last check ~10 AM, 2026-05-28).
  Started 2026-05-27 16:45 CEST. Already ~17 h in. SCF on iter 21 of ~27 needed.
- **Dependent restart queued:** `3190046` (`--dependency=afterany:3182375`). Smart:
  skips SCF if `scf_k08.out` already shows "convergence has been achieved", skips
  NSCFs if their output already has `eband, Ef` line.
- **What it computes:** SCF (scalar-rel, 8×8×6 k-mesh, on the relaxed structure) →
  copy `.save` to two NSCF outdirs → NSCF [001] (force-theorem SOC, `lforcet=.true.`,
  `noncolin`, `lspinorb`, fully relativistic USPP, `nosym`/`noinv`) → NSCF [100]
  (same but `angle1=90`) → script extracts `eband` from both, prints
  `MAE = eband[100] − eband[001]` in meV/cell and MJ/m³, with the
  `+10.4 meV/cell / +15.9 MJ/m^3` unrelaxed reference printed alongside.
- **Files:** `scf_k08.in`, `nscf_001_k08.in`, `nscf_100_k08.in`, `tier2_k08.slurm`,
  `tier2_k08_restart.slurm`. Pseudo is a symlink to
  `../fe6co2ge_mae_qe/pseudo/`.
- **Expected outcome:** A real number replacing `15.9 MJ/m^3` for the relaxed cell
  at 8×8×6 k-mesh. **Range guess: 8–25 MJ/m³**, direction unpredictable
  (MAE is sensitive to lattice). This is **one point**; the full convergence
  sweep (12×12×8, 16×16×12 NSCFs) is the next phase.

### Tiers 4-5 — not yet started
- **Tier 4 (self-consistent SOC):** two full SOC SCFs at the relaxed cell, one
  with magnetization along [001], one along [100], compute total-energy
  difference. Compare to force-theorem MAE. For 3d systems they usually agree
  within ~10–20%.
- **Tier 5 ($T_c$ from exchange + MC):** Heisenberg exchange constants by
  energy-mapping or magnetic-force theorem, then classical Monte Carlo. Provides
  the first structure-specific $T_c$ for Fe$_6$Co$_2$Ge (vs. the GNN's
  composition-extrapolated 459 K).

---

## Cluster layout

LUNARC cosmos. SSH: `ssh cosmos-pkf.lunarc.lu.se` (no password needed).
Detailed runtime notes (modules, partitions, gotchas, restart machinery, sync
filters, `disk_io` choices) live in `validation/QE_NOTES.md`. Don't repeat
mistakes documented there.

### Directory convention
Each case has its own subdir under `validation/<case>/`:
```
validation/
├── DFT_validation_summary.md         # original smoke-runs summary (Fe2Co, VFe15, Fe6Co2Ge SCF)
├── QE_NOTES.md                        # runtime manual: how to use QE, mistakes, restart logic
├── fe2co_qe/                          # original Fe2Co SCF
├── vfe15_qe/                          # original VFe15 SCF
├── fe6co2ge_qe/                       # original Fe6Co2Ge SCF (smoke)
├── fe6co2ge_mae_qe/                   # original force-theorem MAE workflow (gave 15.9 MJ/m^3)
│   ├── pseudo/                        # shared PSlibrary PBEsol pseudos (Fe/Co/Ge, USPP + rel-USPP + PAW)
│   ├── ft_scf_fm.{in,out}             # scalar SCF on unrelaxed
│   ├── ft_nscf_001_long.out           # NSCF [001] (final, gave eband for headline)
│   ├── ft_nscf_100_resume4.out        # NSCF [100]
│   └── Fe6Co2Ge_result_summary_2026-03-27.md
├── fe6co2ge_relax/                    # TIER 1 — vc-relax (DONE)
│   ├── pseudo -> ../fe6co2ge_mae_qe/pseudo
│   ├── vc_relax.{in,out,slurm}
│   ├── relaxed_structure.txt
│   ├── Fe6Co2Ge_relax_result_summary_2026-05-26.md
│   └── .latest_jobid                  # the jobid of the final run (3163032)
├── fe6co2ge_tier2/                    # TIER 2/3 — SCF + MAE on relaxed (RUNNING)
│   ├── pseudo -> ../fe6co2ge_mae_qe/pseudo
│   ├── scf_k08.{in,out}               # SCF on relaxed structure, 8×8×6
│   ├── nscf_001_k08.{in,out}          # force-theorem NSCF [001] at 8×8×6
│   ├── nscf_100_k08.{in,out}          # force-theorem NSCF [100] at 8×8×6
│   ├── tier2_k08.slurm                # primary submit script (linear SCF→NSCFs flow)
│   ├── tier2_k08_restart.slurm        # smart-restart variant (skips completed steps)
│   ├── tmp/                           # synced checkpoint state (excludes *.wfc*)
│   └── .latest_jobid                  # current/most-recent jobid
└── qe_smoke/                          # original quick-SCF inputs/outputs for all 3 candidates
```

### Live cluster state (as of handoff, 2026-05-28 ~11:07 AM CEST)
- Cluster control plane is responding again: `scontrol ping` reports
  `Slurmctld(primary) at cosmos-slurm1 is UP`.
- Job 3182375 (Tier 2 main): RUNNING on cx07, ~18 h 23 min elapsed, on SCF iter 23
- Job 3190046 (Tier 2 restart): PENDING with `Dependency=afterany:3182375`
- Both expected to terminate today; final MAE in SLURM log (3190046 if restart
  runs, 3182375 if SCF + both NSCFs all finished in the first job — unlikely)

To check status from a fresh chat:
```bash
ssh cosmos-pkf.lunarc.lu.se 'squeue -u $USER; cat $HOME/Edo/Magnets/validation/fe6co2ge_tier2/.latest_jobid'
ssh cosmos-pkf.lunarc.lu.se 'tail -40 $HOME/Edo/Magnets/logs/fe6co2ge-t2-k08-*.out; tail -40 $HOME/Edo/Magnets/logs/fe6co2ge-t2-k08-rs-*.out 2>&1'
```

Where the MAE will appear (in either job's SLURM log):
```
eband[100] - eband[001] = +X.XXXXXXXXXX eV/cell = +Y.YYYY meV/cell = +Z.ZZZ MJ/m^3
(reference: unrelaxed GNoME = +10.41 meV/cell = +15.93 MJ/m^3)
```

---

## What to do once Tier 2 finishes

1. **Harvest the MAE number** from the SLURM log of the last-to-finish job
   (probably 3190046). Verify both `scf_k08.out` ends with "convergence has been
   achieved", and both NSCF outputs contain `eband, Ef`.
2. **Update the paper** at the four places listed below:
   - `abstract.tex`: replace `15.9 MJ/m^3` with the new value; rephrase
     surrounding sentence to say "on the relaxed geometry" rather than
     "first-pass scout"
   - `introduction.tex`: same; the lead paragraph about Fe$_6$Co$_2$Ge
   - `validation.tex` "First-Pass Magnetocrystalline Anisotropy" subsection:
     replace the band energies, the meV/cell, the MJ/m³, and the comparison
     paragraph (Nd$_2$Fe$_{14}$B / SmCo$_5$ context)
   - `conclusion.tex`: replace the MJ/m³ value
3. **Write a Tier 2 result summary** at
   `validation/fe6co2ge_tier2/Fe6Co2Ge_tier2_result_summary_2026-MM-DD.md`,
   mirroring the Tier 1 summary template.
4. **Decide if the convergence sweep is needed for the paper version**, or if a
   single denser k-mesh point (12×12×8) is enough to confirm it's converged. If
   yes, launch Phase 1 (denser NSCFs reusing the existing SCF charge — fast).
5. **Optionally launch Tier 4** (SCF SOC cross-check at the relaxed cell, two
   full SCFs).
6. **Tier 5** (exchange + MC for $T_c$) is the heaviest remaining piece, can be
   deferred.

---

## What could go wrong with Tier 2 / how to debug

- **Both jobs hit walltime before NSCFs finish.** Submit another dependent
  restart: `sbatch --dependency=afterany:3190046 tier2_k08_restart.slurm`. The
  smart-restart logic skips whatever is done.
- **Restart fails to detect the SCF charge.** Check `validation/fe6co2ge_tier2/tmp/
  fe6co2ge_t2_scf/fe6co2ge_t2_scf.save/` has `charge-density.dat` +
  `data-file-schema.xml`. The sync filter excludes `.wfc*` so those won't be on
  /home, but NSCFs only need charge density.
- **`eband, Ef` line missing from NSCF output.** Means NSCF didn't complete; rerun.
- **MAE is wildly different from 15.9** (say < 5 or > 30). Don't panic — that's
  what relaxation can do. Sanity-check: the SCF reached `conv_thr` (`1e-9`),
  both NSCFs ran the same number of iters, magnetization in NSCF output looks
  sensible (~17 μB/cell). If MAE is *negative* (easy axis flipped to in-plane),
  that would be a major paper-narrative change — verify with the convergence
  sweep before believing it.

---

## Other context worth carrying forward

- **Paper figures:** `paper/figures/pipeline.{pdf,png}` is the headline pipeline
  figure (HTML+CSS+Chrome-headless render, source in
  `scripts/make_pipeline_figure.{html,sh}`). All 23 slide-deck figures live in
  `docs/results_slide/*.png`. They're slide-style — for the paper, regenerate
  with `paper/figures/` resolution.
- **The original MAE workflow** used different (unrelaxed) geometry and a
  slightly different parallelization (`-nk 12`, 24 cores). Tier 2 matches the
  cutoffs/pseudos but uses 48 cores and 8×8×6 k-mesh (denser).
- **Sanvito 2017 Heusler synthesized compounds** — the paper currently cites
  "Co$_2$MnTi, Mn$_2$PtPd"; I flagged earlier that it's probably Mn$_2$PtGa
  (one of them). Worth verifying against the actual Sci. Adv. paper before
  submission.
- **Author email** in `paper/main.tex` is `edoardo.vaira@icloud.com`.
- **Cluster project allocation:** `lu2025-7-16`, 5000 core-h/month. Used so far
  this month: ~6000 core-h between Tier 1 (~80 h × 48 cores = ~3,800 core-h)
  and current Tier 2 (~17 h × 48 = ~800 core-h). Plenty left.

---

## Quick links

| File | Purpose |
|---|---|
| `validation/QE_NOTES.md` | QE runtime manual (mistakes / restart / sync / parallelization) |
| `validation/fe6co2ge_relax/Fe6Co2Ge_relax_result_summary_2026-05-26.md` | Tier 1 result |
| `validation/fe6co2ge_relax/relaxed_structure.txt` | Canonical relaxed Fe$_6$Co$_2$Ge geometry |
| `validation/fe6co2ge_tier2/tier2_k08_restart.slurm` | Restart script for Tier 2 |
| `paper/main.tex` | Paper master file |
| `paper/Makefile` | `make` builds the paper |
| `PROJECT_RESULTS_SUMMARY_2026-03-29.md` | Frozen state of the project before this DFT campaign |
