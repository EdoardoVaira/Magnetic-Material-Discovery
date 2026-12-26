# Magnetic Material Discovery

<img alt="The magnetic field of a dipole, cut open: nested glowing sheets that meet at the magnet in the centre" src="docs/assets/hero.webp">

**A neural network that reads a crystal structure and predicts its magnetism, used to map 554,054 candidate
materials and checked with quantum-mechanical calculations.**

The strongest permanent magnets depend on rare-earth elements with a fragile supply chain. The space of possible
alternatives is far too large to simulate one by one. This project uses machine learning to search it quickly,
then spends expensive first-principles calculations only on the most promising candidates.

[Paper draft (PDF)](paper/main.pdf) · [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Repository](#repository)

## How it works

<img alt="Training data from Materials Project, JARVIS and MAGNDATA feeds one equivariant graph network. It turns a crystal structure into atoms and neighbours, runs five rounds of message passing, and makes seven predictions." src="docs/assets/method.png">

1. **Unify the data.** Materials Project, JARVIS and MAGNDATA are merged into 198,569 crystal graphs, with
   duplicates matched by structure.
2. **Learn from partial labels.** One equivariant graph network predicts seven targets. Each material
   contributes only to the targets it has labels for.
3. **Screen at scale.** The model maps the public GNoME near-hull release, and a strict filter reduces it to
   285 candidates that are rare-earth-free, metallic and non-cubic, and predicted to be near-stable and
   magnetic above room temperature.
4. **Check with DFT.** Selected candidates go through Quantum ESPRESSO.

## Results

<img alt="Nested circles with areas to scale: 554,054 crystals screened, 183,553 predicted magnetic, 285 shortlisted" src="docs/assets/search.png">

Circle areas are to scale. The last two counts are model predictions, not experiments.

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

**A cautionary result.** A good permanent magnet also needs strong magnetic anisotropy, which locks its
magnetization in one direction. For Fe₆Co₂Ge, the fast method common in materials screening (the force theorem)
predicted 29 MJ/m³, more than SmCo₅, one of the strongest rare-earth magnets. A full self-consistent calculation
gave almost zero. With the two methods this far apart, Fe₆Co₂Ge is a confirmed ferromagnet but not a confirmed
permanent magnet, and it shows why fast estimates need checking. Details are in the [paper draft](paper/main.pdf).

**Limitations.** The model is weakest on antiferromagnets (F1 0.34), and its transition temperatures (63 K mean
error) are rough because few measured values exist to train on.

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

The dataset, trained checkpoint and GNoME files are too large for git. The commands above use default settings.
The published model was trained with:

```bash
python -m magnets.train \
  --raw-filename magnetic_unified.jsonl \
  --output-dir runs/reproduce_v2 \
  --batch-size 64 --patience 20 \
  --selection-metric ordering_macro_f1_then_magnetization \
  --uncertainty-weighting \
  --magnetic-loss-weight 0.5 --moment-consistency-loss-weight 0.25
```

## Repository

```text
src/magnets/      dataset, graph, model, training and screening code
tests/            unit tests
scripts/          cluster jobs and figure scripts
validation/       DFT inputs and outputs, one folder per case
paper/            current draft (PDF)
docs/             README figures
```

This is work in progress. The paper is a draft and results may change.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff). Released under the [MIT license](LICENSE).
