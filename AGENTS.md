# Agent guide

Instructions for AI agents working in this repo. `CLAUDE.md` imports this file, so edit only this one.

## Start here

1. [docs/STATUS.md](docs/STATUS.md): what is done, what is missing.
2. [docs/ROADMAP.md](docs/ROADMAP.md): open tasks with "done when" criteria. Pick one unless the user gave you another.
3. Then the doc for your area:

| Working on | Read |
|---|---|
| Any number or claim | [docs/RESULTS.md](docs/RESULTS.md) |
| Data, checkpoints, retraining | [docs/DATA.md](docs/DATA.md) |
| DFT or the cluster | [validation/README.md](validation/README.md), then [validation/QE_NOTES.md](validation/QE_NOTES.md) |
| The paper | `paper/*.tex`, one file per section |

## Commands

```bash
make setup   # .venv with all dependencies
make test    # unit tests, a few seconds, no data needed
make lint    # ruff
make paper   # paper/main.pdf
python scripts/figures/readme/crystal.py    # README hero image (needs Chrome and a GPU, about a minute)
python scripts/figures/readme/overview.py   # README method figure
```

Run `make test` and `make lint` after changing code, and `make paper` after changing LaTeX.

## Code map (`src/magnets/`)

| Module | Role |
|---|---|
| `data/records.py` | `MaterialsProjectRecord`, the schema every source is converted to; JSONL I/O |
| `data/sources.py` | Downloaders and loaders for each public source |
| `data/temperatures.py` | Curie/Neel tables, formula-level hints, label cleaning |
| `data/merge.py` | Structure-aware deduplication and merging |
| `data/datasets.py` | PyTorch Geometric datasets |
| `data/build.py` | CLI: build the dataset |
| `graph.py` | Crystal to graph, node and edge features |
| `model.py` | `MagNet`, the multitask network |
| `train.py` | CLI: training loop, losses, metrics |
| `screening/candidates.py` | Prediction record, ranking scores, shortlists |
| `screening/report.py`, `visualization.py` | HTML/CSV output, 3D structure figures |
| `screening/run.py` | CLI: inference over GNoME, merging shards |

## Science rules

- **Fe6Co2Ge is not a confirmed hard magnet.** The 15.9 and 29.25 MJ/m³ values are force-theorem
  estimates that the self-consistent check did not reproduce. Never quote them without saying so.
- **Do not overstate novelty.** Predicting Tc from structure has prior work. Name the specific combination
  that is new, and check the literature before writing "first".
- **Do not treat formula-level Tc values as ground truth.** They belong in `transition_temperature_hint_k`,
  never in `transition_temperature_k`.
- **Label model predictions as predictions**, separate from DFT results and experiments.
- **Every number needs a source.** Add new ones to `docs/RESULTS.md` with the file they came from.

## Working rules

- Ask the user before submitting, cancelling or changing cluster jobs, or running anything that uses allocation hours.
- Ask before deleting anything in `data/`, `runs/` or `validation/`. Git does not track the first two, so deletions are permanent.
- Keep `validation/<case>/` folder names. Slurm scripts, `pseudo` symlinks and the cluster checkout depend on them.
- Changing features in `graph.py` or layers in `model.py` can break existing checkpoints. If you must, bump
  `GraphConfig.feature_version` and say so.
- The GitHub repo is public. Keep API keys, usernames and personal details out of tracked files.
- Do not build on anything in `archive/`; it is history.

## Before you finish

- Update `docs/STATUS.md` and `docs/ROADMAP.md` if the state of the project changed.
- Record new DFT results as `RESULT.md` in the case folder and add a row to `validation/README.md`.
- Tell the user what you did not verify.
