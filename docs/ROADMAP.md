# Roadmap

Open tasks, most important first. Delete a task when it is done and update [STATUS.md](STATUS.md).

**Needs user** marks tasks that require cluster access, credentials or a decision.

## 1. Recover the missing files (needs user)

Find the files listed as missing in [DATA.md](DATA.md) on the cluster and copy them here or to a backup.

*Done when:* each one is backed up, or confirmed lost and noted in DATA.md.

## 2. Settle the Fe6Co2Ge anisotropy (needs user)

The paper's conclusion rests on Tier 4, which has no local record. `QE_NOTES.md` describes two ways a
self-consistent run can give a false near-zero result: the [100] moment rotating back towards the easy axis,
and seeding both runs from the collinear charge.

- Write `validation/fe6co2ge_tier4/RESULT.md` with energies (F and E), k-mesh, smearing and convergence.
- Check the final moment direction in both runs. If [100] rotated, rerun with constrained magnetization.

*Done when:* the final moment directions are documented and the paper's claim matches the evidence.

## 3. Get the paper ready to submit

- [ ] `validation.tex`, structure section and figure caption: both still present uniaxial anisotropy as a
      finding, which contradicts the later result.
- [ ] `validation.tex` and `discussion.tex`: add a citation for the force theorem overestimating anisotropy.
- [ ] Explain why the parity plot gives slightly different errors (0.0404, 0.0534) from the metrics table
      (0.0395, 0.0529).
- [ ] Back up the "first systematic magnetic screening of GNoME" claim with a literature search, or soften it.
- [ ] State the Tc limits plainly: 477 labels with a mean of 93 K, so a 300 K cutoff is extrapolation.
- [ ] Check the Sanvito 2017 compounds (Co2MnTi, Mn2PtPd) against the original paper.

*Done when:* every box is ticked and `make paper` runs cleanly.

## 4. Validate more candidates (needs user)

Only three candidates have DFT, all cubic or trigonal Fe-rich compounds. The full screen left 285.
Start from `paper/tables/landscape_top_refree.csv`. Relax first, then compare FM, FiM and NM, then run
self-consistent SOC only on what survives.

*Done when:* at least five more candidates have a `RESULT.md`.

## 5. Improve the model

- **Uncertainty:** train 5 or more seeds and report the spread for each candidate.
- **Harder test split:** the split is random over materials, so related compositions can fall on both sides.
  Add a split grouped by composition and report both.
- **Transition temperature:** pre-train on the DFT labels, then fine-tune on structure-matched Tc data.
- **Backbone:** compare against a pre-trained MACE model.
- **AFM:** F1 is 0.34, the weakest class.

## 6. Tc for Fe6Co2Ge (needs user)

Tier 5: exchange couplings, then Monte Carlo. Low value unless task 2 shows useful anisotropy.

## 7. Code housekeeping

- `train.py` is over 1,100 lines. Losses, metrics and the CLI could be separate modules.
- `CrystalMagneticBenchmarkDataset` and two Materials Project downloaders in `data/sources.py` are unused.
- The default `--run-dir` in `screening/run.py` names a run that no longer exists.
- There is no end-to-end test covering build, train and screen on a tiny dataset.
- `scripts/cluster/qe_pw.slurm` lacks the thread caps and sync filters that `QE_NOTES.md` requires.
