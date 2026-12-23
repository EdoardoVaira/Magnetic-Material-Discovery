# Status

Last reviewed 2026-12-23, from local files only. The cluster was not checked.

| Part | State |
|---|---|
| Dataset | Built: 198,627 records, 198,569 graphs. The built file is not on this machine. |
| Model | Trained: `full_clean_v2_uncertainty_ordering`. Metrics are here, the checkpoint is not. |
| Screening | Done twice: 406,873 structures (March), then all 554,054 (used in the paper). Only the March outputs are here. |
| DFT ground states | Done for Fe2Co, VFe15 and Fe6Co2Ge. The FiM run for Fe6Co2Ge did not converge. |
| Fe6Co2Ge anisotropy | Unresolved. See below. |
| Paper | Full draft, builds to 29 pages. Fixes needed before submission are in the roadmap. |

## Fe6Co2Ge: five planned tiers

| Tier | What | State |
|---|---|---|
| 1 | Relax the structure | Done |
| 2, 3 | Force-theorem anisotropy on the relaxed cell, k-converged | Done: +29.25 MJ/m³ |
| 4 | Self-consistent SOC cross-check | Done according to the paper: at most about 0.4 MJ/m³. No result note or raw output here. |
| 5 | Exchange couplings and Monte Carlo for Tc | Not started |

Tiers 2 and 4 disagree by about two orders of magnitude. The paper treats Tier 4 as correct. That is the
sensible default, but the evidence needs checking first (roadmap task 2).

## Biggest risk

The trained checkpoint, the built dataset, the full 554k screening output and the Tier 4 results are not on
this machine. They may still be on the cluster. Until they are recovered, several paper figures and its main
anisotropy conclusion cannot be reproduced. Details: [DATA.md](DATA.md).
