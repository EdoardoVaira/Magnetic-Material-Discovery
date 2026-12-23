# DFT validation

One folder per calculation. **Read [QE_NOTES.md](QE_NOTES.md) before running anything**: it records the
mistakes already made on the cluster and the settings that work.

| Folder | What | State |
|---|---|---|
| `qe_smoke/` | Quick FM / FiM / NM runs for all three candidates | Done: [RESULT](qe_smoke/RESULT.md) |
| `fe2co_qe/`, `vfe15_qe/`, `fe6co2ge_qe/` | GNoME structures and SCF inputs per candidate | Inputs only |
| `fe6co2ge_mae_qe/` | First force-theorem anisotropy, unrelaxed cell | Superseded: [RESULT](fe6co2ge_mae_qe/RESULT.md) |
| `fe6co2ge_relax/` | Tier 1: full relaxation | Done: [RESULT](fe6co2ge_relax/RESULT.md) |
| `fe6co2ge_tier2/` | Tiers 2 and 3: k-converged force theorem, relaxed cell | Not confirmed: [RESULT](fe6co2ge_tier2/RESULT.md) |
| Tier 4 | Self-consistent SOC cross-check | **Missing here**, see [the roadmap](../docs/ROADMAP.md) |

In `fe6co2ge_mae_qe/`, the `ft_*.in` files are the final workflow. The rest (`mae_`, `run_`, `resume_`,
`rescue_`, `restart16_`, `stage_`, `smoke_`, `continue_`) are earlier attempts at a self-consistent run.

## Adding a calculation

1. Create `validation/<material>_<purpose>/` with the `.in` and `.slurm` files. Start from
   `fe6co2ge_relax/vc_relax.slurm`, and add the thread caps from QE_NOTES.md.
2. Use the relaxed cell in `fe6co2ge_relax/relaxed_structure.txt` for further Fe6Co2Ge work.
3. When it finishes, write `RESULT.md` with job ID, settings, convergence, numbers and caveats.
4. Add a row above and update [docs/RESULTS.md](../docs/RESULTS.md).

Folder names are fixed: scripts, `pseudo` symlinks and the cluster checkout refer to them.
