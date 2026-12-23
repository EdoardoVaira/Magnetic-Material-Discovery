# Data and large files

`data/` and `runs/` are not in git. This is what they hold and what is missing.

## On this machine

| Path | Contents |
|---|---|
| `data/raw/sources/` | Downloaded Tc tables (NEMAD, Court & Cole) and MAGNDATA files, 101 MB |
| `data/raw/magnetic_unified.manifest.json` | Summary of the built dataset |
| `runs/full_clean_v1_r3_128g/` | Metrics of the earlier model |
| `runs/full_clean_v2_uncertainty_ordering/` | Metrics, history and test predictions of the published model |
| `runs/gnome_screen_..._merged/` | Shortlists and report from the March screen |

## Missing

Checked on 2026-12-23. These may still exist in the cluster checkout.

| File | Needed for | Can it be rebuilt? |
|---|---|---|
| `runs/full_clean_v2_uncertainty_ordering/best_model.pt` | Any new screening, parity figure | Retrain on a GPU; results will differ slightly |
| `data/raw/magnetic_unified.jsonl` | Training | Yes, but public databases have changed since March 2026 |
| `data/gnome_screen/landscape.csv` | All four landscape figures and the paper's table | Needs the checkpoint and GNoME files |
| `data/gnome/` (summary CSV and `by_id.zip`) | Screening | Download the public GNoME release |
| Tier 4 inputs and outputs | The paper's anisotropy conclusion | Rerun on the cluster |
| Final force-theorem outputs and Tier 2 k-sweep | Tier 2 and 3 evidence | Rerun on the cluster |
| `validation/fe6co2ge_mae_qe/pseudo/` | Every Fe6Co2Ge run | `scripts/cluster/qe_fetch_fe6co2ge_uspp.sh` |

`validation/fe6co2ge_tier2/tmp/` (29 MB) holds leftover QE mixing files that cannot restart a calculation.

## Settings of the published model

The defaults in `train.py` differ from the published run. This matches the recorded configuration:

```bash
python -m magnets.train \
  --raw-filename magnetic_unified.jsonl \
  --output-dir runs/reproduce_v2 \
  --batch-size 64 --patience 20 \
  --selection-metric ordering_macro_f1_then_magnetization \
  --uncertainty-weighting \
  --magnetic-loss-weight 0.5 --moment-consistency-loss-weight 0.25
```

On the cluster, use `scripts/cluster/train_masked_multitask_mp.slurm` with matching environment variables.
