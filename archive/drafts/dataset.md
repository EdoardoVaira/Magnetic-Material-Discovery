# Dataset (Draft)

## 3.1 Overview

Training a multitask model for magnetic materials screening requires labels for thermodynamic stability, electronic structure, and magnetic properties---but no single public database provides all of these for the same structures. The Materials Project offers broad coverage of formation energies, band gaps, and magnetic orderings, but has limited experimental transition temperature data. JARVIS-DFT covers a partially overlapping set of materials with independently computed properties. MAGNDATA provides experimentally determined magnetic structures with transition temperatures, but only for ~2,000 compounds. NEMAD offers the largest collection of experimental Curie and Neel temperatures (~67,000 entries), but most entries are formula-level without associated crystal structures.

Our dataset pipeline addresses this heterogeneity by merging records from all four sources into a single unified dataset, using structure-aware deduplication to avoid redundant entries and masked labels to handle incomplete coverage. Each record contributes only to the targets it has labels for during training.

## 3.2 Data Sources

**Materials Project.** We download summary records via the MP API, retaining structures with 1--40 sites. For each material, we extract the crystal structure, formula, number of sites, energy above hull, formation energy per atom, band gap, total magnetization, and magnetic ordering label (NM, FM, FiM, or AFM). We additionally query the magnetism endpoint to retrieve per-site magnetic moments (magmoms) where available. No restrictions on stability or theoretical status are applied at this stage; filtering is deferred to training configuration.

**JARVIS-DFT.** We load the JARVIS jdft_3d dataset (~40,000 3D materials), extracting crystal structures (from lattice matrices and fractional coordinates), formation energies, band gaps (OptB88vdW functional), energy above hull, and total magnetic moments. JARVIS records do not carry magnetic ordering labels or per-site moments, so these fields remain masked after ingestion.

**MAGNDATA.** We crawl the Bilbao Crystallographic Server's MAGNDATA database, downloading magnetic CIF (mcif) files and parsing transition temperatures from entry pages. Each MAGNDATA entry provides an experimentally determined magnetic structure with per-site moment vectors and an associated transition temperature (Curie or Neel). We infer the magnetic ordering class from the site moment pattern: if all significant moments share the same sign, the material is labeled FM; if moments of opposite sign are present with near-complete cancellation, AFM; with partial cancellation, FiM; and if no site exceeds a 0.1 mu_B threshold, NM. The transition temperature type (Curie vs. Neel) is assigned based on the inferred ordering. These are our highest-confidence structure-matched experimental labels for transition temperature.

**NEMAD and external Curie/Neel data.** We support ingestion of formula-level transition temperature tables from NEMAD, Court & Cole, and similar sources. These are loaded from CSV or JSON files with auto-detected column formats. Because formula-level Tc/TN values cannot be reliably associated with a specific polymorph, they are attached as *hint* metadata rather than ground-truth labels. The distinction between `transition_temperature_k` (structure-matched, used as training target) and `transition_temperature_hint_k` (formula-matched, available for optional side supervision) is maintained throughout the pipeline. Values exceeding 2,000 K are discarded as likely extraction errors.

**CIF + Tc datasets.** For datasets that provide crystal structures paired with experimental transition temperatures (e.g., the NEMAD+ICSD aligned dataset), we load structures directly from CIF files and assign `direct_structure` match strategy, treating these as trusted structure-matched labels.

## 3.3 Multi-Source Merging and Deduplication

Records from different sources frequently describe the same material, often with slightly different structural relaxations. Merging by formula alone would fail to distinguish polymorphs---a critical requirement since magnetic ordering, band gap, and stability can differ dramatically between crystal structures of the same composition.

We implement structure-aware deduplication using pymatgen's `StructureMatcher` with tolerances of 0.1 A for lattice and site distances and 2 degrees for angles. To make matching tractable for large datasets, we first bin records by a lightweight signature: (normalized formula, number of sites, discretized volume per atom, discretized lattice parameter ratios). Full structure matching is only attempted between records that fall into the same or neighboring bins.

When two records match, their fields are merged using a fill-missing strategy: each field is taken from whichever record provides it, with priority given to the source that has more labeled fields. Source provenance is tracked via `source_tags`, so the training pipeline can later identify which sources contributed to each record.

## 3.4 Label Cleaning

Several cleaning steps are applied after merging:

**Contradictory transition temperature removal.** Formula-matched Tc/TN hints are stripped from records where DFT indicates nonmagnetic ordering (ordering = NM) or negligible moment (|moment_per_atom| < 0.01 mu_B). These contradictions arise from formula-matching errors where the experimental Tc belongs to a different polymorph or oxidation state.

**Tc/TN type consistency.** Trusted transition temperature labels are removed when the temperature type conflicts with the magnetic ordering: a Neel temperature on a ferromagnet, or a Curie temperature on an antiferromagnet.

**Moment sign normalization.** Some MAGNDATA entries report negative total magnetization for antiferromagnets while storing a positive moment_per_atom as the absolute value. We detect and correct these inconsistencies so that moment_per_atom consistently reflects |total_magnetization| / N_sites.

**Exact duplicate collapse.** Records with identical structure dictionaries (by SHA-1 hash) that survived source merging---typically duplicate MP material IDs---are collapsed, keeping the record with the most supervision labels and merging any additional fields from the duplicate.

## 3.5 Class Balancing

Nonmagnetic materials outnumber magnetic ones in general-purpose databases. To prevent the ordering classifier from being overwhelmed by the NM class, we optionally cap the ratio of nonmagnetic to magnetic records. A record is classified as magnetic if its ordering label is FM, FiM, or AFM, or if its |moment_per_atom| exceeds 0.1 mu_B. The excess nonmagnetic records are randomly subsampled to a configurable maximum ratio (default: 2:1 nonmagnetic-to-magnetic).

## 3.6 Crystal Graph Construction

Each crystal structure is converted to a periodic graph for use with PyTorch Geometric. Given a crystal structure, we compute the neighbor list with periodic boundary conditions using a radial cutoff (default: 5.0 A). Atoms become nodes and interatomic bonds become directed edges.

### Node Features

Each node carries two feature groups:

**Scalar chemical features** (13 dimensions): normalized group, row, Pauling electronegativity, atomic radius, metallic radius, valence electron count, d-electron count, f-electron count, Mendeleev number, and a one-hot encoding of the electronic block (s/p/d/f). All features are scaled to approximately unit range.

**Geometric environment features** (10 dimensions): for each atom, we compute statistics over its local coordination environment---mean, standard deviation, minimum, and maximum neighbor distances (normalized by cutoff); mean and standard deviation of neighbor atomic numbers; a coordination geometry dipole norm (asymmetry of the neighbor shell direction distribution); and the Frobenius norm and determinant of the neighbor orientation tensor. These features encode the local structural environment without requiring explicit symmetry analysis. The neighbor count is log-transformed.

Additionally, each node is assigned a learned embedding from an embedding table indexed by atomic number (up to Z = 118). The chemical features and geometric features are concatenated, passed through a two-layer MLP with layer normalization, and added to the atomic number embedding to form the initial scalar node state.

### Edge Features

Interatomic distances are expanded into a Gaussian radial basis (default: 64 Gaussians, linearly spaced from 0 to cutoff, width 0.5 A), multiplied by a cosine envelope that smoothly decays to zero at the cutoff:

$$w(r) = \frac{1}{2}\left(\cos\left(\frac{\pi r}{r_\text{cut}}\right) + 1\right)$$

The Gaussian RBF features are concatenated with the raw distance and its reciprocal, yielding a 66-dimensional edge feature vector. Edge direction vectors (Cartesian displacement from source to target, accounting for periodic image offsets) are stored separately and used by the equivariant message passing layers.

### Masked Multitask Labels

Each graph carries target values and corresponding boolean masks for all prediction tasks:

| Target | Mask field | Coverage source |
|--------|-----------|-----------------|
| Energy above hull | `energy_mask` | MP, JARVIS |
| Formation energy per atom | `formation_energy_mask` | MP, JARVIS |
| Band gap | `band_gap_mask` | MP, JARVIS |
| Magnetic moment per atom | `magnetization_mask` | MP, JARVIS (not MAGNDATA AFM) |
| Magnetic ordering class | `ordering_mask` | MP, MAGNDATA |
| Per-site moments | `site_moment_mask` | MP magnetism endpoint, MAGNDATA (not AFM) |
| Transition temperature | `transition_temperature_mask` | MAGNDATA, CIF+Tc datasets |
| Is magnetic (binary) | `magnetic_mask` | Inferred from ordering or moment |

A special case: MAGNDATA antiferromagnetic entries have their magnetization and site-moment masks set to false. This is because MAGNDATA reports sublattice moments in a magnetic space group convention that is not directly comparable to the |total_magnetization|/N convention used by the Materials Project and JARVIS. Including them would create conflicting supervision signals.

The masked loss formulation allows each record to contribute to exactly the targets it has reliable labels for, enabling effective use of the full heterogeneous dataset without imputation or label hallucination.

## 3.7 Dataset Statistics

The full public build merges records from all supported sources. In a representative build configuration:

- **Materials Project**: ~60,000--120,000 records (depending on chunk configuration), providing energy above hull, formation energy, band gap, total magnetization, ordering labels, and per-site moments for a substantial fraction
- **JARVIS-DFT**: ~30,000--40,000 records, providing formation energy, band gap, energy above hull, and total magnetization
- **MAGNDATA**: up to ~2,000 records with experimentally determined magnetic structures and transition temperatures
- **CIF+Tc datasets**: variable, depending on available structure-linked Tc/TN sources

After structure-aware merging, deduplication, and filtering for records with at least one label, the unified dataset typically contains on the order of 100,000 unique crystal structures. Label coverage varies by target: energy and formation energy have near-complete coverage from DFT sources, while transition temperature has coverage of only a few percent, concentrated in the MAGNDATA and CIF+Tc subsets.

The ordering class distribution is dominated by NM materials in the raw data; after balancing, the dataset typically contains roughly equal representation of magnetic (FM + FiM + AFM) and nonmagnetic materials, with FM as the largest magnetic subclass.

## 3.8 PyTorch Geometric Dataset

The processed dataset is stored as a PyTorch Geometric `InMemoryDataset`. During processing, each record is converted to a `Data` object via the crystal graph builder, with all target values and masks attached as tensor attributes. The processed graphs are collated and saved to disk along with metadata recording graph construction parameters, label coverage statistics, class counts, and the list of any material IDs that were skipped due to graph construction failures (e.g., no neighbors within cutoff).

Processed files are cached with a filename that encodes the graph configuration (cutoff, number of radial basis functions, radial width, and feature version), so that different graph hyperparameters produce separate cache files without overwriting each other.
