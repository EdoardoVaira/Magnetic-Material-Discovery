# Magnetic Material Discovery

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.webp">
  <img alt="Rendered lattice of Fe6Co2Ge, with arrows showing parallel magnetic moments" src="docs/assets/hero-light.webp">
</picture>

**A neural network that reads a crystal structure and predicts its magnetism, used to map 554,054 candidate
materials and checked with quantum-mechanical calculations.**

The strongest permanent magnets depend on rare-earth elements with a fragile supply chain. The space of possible
alternatives is far too large to simulate one by one. This project uses machine learning to search it quickly,
then spends expensive first-principles calculations only on the most promising candidates.

[Results](#results) · [Quick start](#quick-start) · [Repository](#repository) · [Status](docs/STATUS.md) · [Roadmap](docs/ROADMAP.md)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview-dark.png">
  <img alt="A crystal structure enters a five-layer equivariant network, which predicts seven properties. Applied to 554,054 GNoME structures, it predicts 370,501 nonmagnetic, 118,369 ferromagnetic, 58,509 ferrimagnetic and 6,675 antiferromagnetic." src="docs/assets/overview-light.png">
</picture>

1. **Unify the data.** Materials Project, JARVIS and MAGNDATA are merged into 198,569 crystal graphs, with
   duplicates matched by structure.
2. **Learn from partial labels.** One equivariant graph network predicts seven targets. Each material
   contributes only to the targets it has labels for.
3. **Screen at scale.** The model maps the public GNoME near-hull release, and a strict filter reduces it to
   285 candidates that are rare-earth-free, metallic and non-cubic, and predicted to be near-stable and
   magnetic above room temperature.
4. **Check with DFT.** Selected candidates go through Quantum ESPRESSO.

## Results

**Model**, on 19,857 held-out materials:

| Magnetic or not | Ordering (4 classes) | Energy above hull | Magnetic moment |
|:---:|:---:|:---:|:---:|
| **94.3%** accuracy | **87.5%** accuracy, 0.69 macro-F1 | **0.040** eV/atom MAE | **0.053** μB/atom MAE |

**DFT checks**, moments in μB/atom:

| Candidate | Predicted | DFT | Predicted moment | DFT moment |
|---|---|---|:---:|:---:|
| Fe₂Co | Ferromagnetic | Ferromagnetic | 2.56 | 2.34 |
| VFe₁₅ | Ferrimagnetic | Ferrimagnetic moments; energies too close to call | 2.29 | 1.93 |
| Fe₆Co₂Ge | Ferromagnetic | Ferromagnetic | 1.98 | 1.92 |

> [!IMPORTANT]
> **No hard magnet has been confirmed.** A quick force-theorem estimate gave Fe₆Co₂Ge an anisotropy larger than
> SmCo₅, but the paper draft reports that a self-consistent calculation found almost none.

Antiferromagnets (F1 0.34) and transition temperatures (63 K MAE, very few labels) are the model's weak spots.
Every number, with its source, is in [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Tested on Python 3.13.

```bash
git clone https://github.com/EdoardoVaira/Magnetic-Material-Discovery.git
cd Magnetic-Material-Discovery
make setup
make test
source .venv/bin/activate
```

Build the dataset, train, and screen:

```bash
export MP_API_KEY=...   # free key from materialsproject.org
python -m magnets.data.build --output data/raw/magnetic_unified.jsonl

python -m magnets.train --raw-filename magnetic_unified.jsonl --output-dir runs/my_model

python -m magnets.screening.run \
  --run-dir runs/my_model \
  --summary-csv data/gnome/stable_materials_summary.csv \
  --cif-zip data/gnome/by_id.zip \
  --output-dir runs/my_screen
```

The dataset, trained checkpoint and GNoME files are not in git. [docs/DATA.md](docs/DATA.md) lists them, along with
the exact settings of the published model.

## Repository

```text
src/magnets/      dataset, graph, model, training and screening code
tests/            unit tests
scripts/          cluster jobs and figure scripts
validation/       DFT inputs, outputs and result notes, one folder per case
paper/            LaTeX source
docs/             status, results, roadmap, data inventory, slides
archive/          superseded drafts and scripts
```

This is unfinished research. Start with the [status](docs/STATUS.md) and [roadmap](docs/ROADMAP.md).
AI agents should read [AGENTS.md](AGENTS.md).

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff). Released under the [MIT license](LICENSE).
