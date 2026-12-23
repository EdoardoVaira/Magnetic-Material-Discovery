# Related Work (Draft)

## 1. Crystal Graph Neural Networks for Materials Property Prediction

Graph neural networks operating on periodic crystal structures have become a dominant paradigm for predicting materials properties from first principles.
**CGCNN** (Xie & Grossman, 2018) introduced the crystal graph representation, encoding atoms as nodes with elemental features and bonds as edges with Gaussian-expanded interatomic distances, predicting scalar properties via graph convolution and mean pooling.
**MEGNet** (Chen et al., 2019) extended this with an explicit global state vector updated at each message-passing step and a Set2Set readout, and demonstrated early multi-property prediction by conditioning on thermodynamic state variables.
**ALIGNN** (Choudhary & DeCost, 2021) introduced a line graph over bond-bond connections to encode angular information explicitly, achieving strong performance across 52 single-task property predictions spanning the JARVIS and Materials Project databases.

A parallel line of work introduced directional and equivariant representations.
**SchNet** (Schutt et al., 2018) pioneered continuous-filter convolutions where edge weights are generated as learned functions of interatomic distance, enabling smooth energy surfaces differentiable for force prediction.
**DimeNet** (Gasteiger et al., 2020) incorporated explicit bond angles via spherical Bessel functions and spherical harmonics in a directed message-passing framework.
**PaiNN** (Schutt et al., 2021) introduced the scalar-plus-vector equivariant architecture, maintaining both SE(3)-invariant scalar features and SE(3)-equivariant vector features per node, coupled through message passing. This design enables prediction of tensorial properties while remaining computationally efficient. Our backbone follows this paradigm: each `EquivariantResidualLayer` maintains scalar and vector states, with edge directions modulating vector messages and vector norms feeding back into scalar updates. Unlike PaiNN, our model is natively periodic and routes its equivariant representations into multiple magnetic property heads rather than molecular tensors.

More recent universal potentials have scaled crystal GNNs across the periodic table.
**M3GNet** (Chen & Ong, 2022) trained a universal interatomic potential on the full Materials Project trajectory dataset (~187k structures), incorporating three-body angular interactions via spherical harmonics.
**CHGNet** (Deng et al., 2023) extended this paradigm by regularizing node features to predict DFT magnetic moments as a proxy for charge state, showing that magnetic moment supervision improves physical fidelity of learned representations. CHGNet is the most closely related prior architecture to ours in that it predicts per-atom magnetic moments from crystal structure; however, it treats moments as an auxiliary regularization target for energy/force prediction, whereas our model treats magnetic properties---ordering, site moments, bulk magnetization, and transition temperature---as primary prediction targets with dedicated readout heads and information routing.
**MACE** (Batatia et al., 2022) unified the Atomic Cluster Expansion (ACE) with equivariant message passing, achieving systematically complete many-body representations that reach four-body correlations in a single layer. MACE foundation models (Batatia et al., 2024), pretrained on >1.6M structures, have become leading baselines on stability prediction benchmarks such as Matbench Discovery. Our current architecture uses a lighter-weight scalar/vector equivariant design rather than MACE's higher-order spherical harmonic machinery, trading some representational completeness for easier integration of diverse magnetic readout tasks.

## 2. Multitask Learning for Crystal Properties

Multitask learning in crystal property prediction remains relatively underexplored.
**MT-CGCNN** (Sanyal et al., 2018) extended CGCNN with shared backbone and multiple output heads for formation energy, band gap, and Fermi energy, demonstrating up to 8% error reduction from inductive transfer between correlated properties. However, MT-CGCNN required all samples to have all target values, precluding heterogeneous data fusion.
**HydraGNN** (Lyons et al., 2024) introduced a multi-headed architecture predicting both graph-level and node-level properties (energy and atomic forces), scaling to >154M structures across multiple GNN backends.
A multi-task GNN for ferromagnetic systems (Long et al., 2022) addressed joint prediction of graph-level and atom-level magnetic properties, but was limited to ferromagnetic compounds.

Our approach extends multitask crystal GNNs in two key ways. First, we use **masked multitask losses** that allow each training sample to contribute only to the targets it has labels for, enabling fusion of heterogeneous data sources (Materials Project, JARVIS, NEMAD, MAGNDATA) with different label coverage into a single training set. Second, we implement **structured information routing**: site-level moment predictions are aggregated into statistics (mean, standard deviation, max, positive/negative fractions, cancellation) that feed as intermediate features into the ordering classification, magnetization regression, and transition temperature heads. This design encodes the physical intuition that site-level magnetic structure is informative about crystal-level magnetic behavior.

## 3. Machine Learning for Magnetic Properties

### Curie and Neel Temperature Prediction

Nelson and Sanvito (2019) trained random forest models on experimental Curie temperatures for ~2,500 known ferromagnets using only chemical composition as input, achieving a mean absolute error of 57 K. This established that composition alone encodes significant Tc information, but the composition-only approach cannot distinguish between polymorphs or leverage structural motifs. Court and Cole (2018) built an auto-generated database of 39,822 Curie and Neel temperature records from the literature using NLP extraction, providing a widely used data source. More recent work by Singh et al. (2023) incorporated DFT-computed electronic structure descriptors into Tc prediction, validating on novel (Zr,Ce)Fe2 compounds, while Belot et al. (2023) benchmarked multiple ML algorithms on the largest available Tc datasets, finding that random forests on atomic property features remain competitive.

For two-dimensional magnets, Kabiraj et al. (2020, 2022) developed an end-to-end DFT-to-Monte-Carlo pipeline computing exchange couplings and simulating Tc for 786 2D materials, then trained deep neural networks on the results with R^2 ~ 0.99. While demonstrating the viability of structure-to-Tc prediction, this approach is specific to 2D crystal types and relies on Heisenberg model Monte Carlo simulations rather than experimental Tc data. Orang et al. (2025) showed that GNN-derived structural features improve composition-based Tc prediction from R^2 = 0.87 to 0.91, pointing toward the value of structure awareness, though their model uses GNN features as composition embeddings rather than operating directly on crystal graphs.

Our model predicts transition temperature directly from crystal structure via a dedicated regression head that receives structural, magnetic, and ordering-level pooled features together with site moment statistics. By training on structure-matched experimental labels rather than simulated Tc values, and by embedding Tc prediction within a multitask framework that jointly learns stability and magnetic properties, our approach occupies a distinct point in the design space: structure-aware, 3D bulk, and grounded in experimental data.

### Magnetic Ordering Classification

Merker et al. (2022) used E(3)-equivariant neural networks to classify magnetic ordering (FM/FiM vs. AFM vs. NM) directly from atomic coordinates, achieving 77.8% accuracy on transition metal and rare earth compounds. A recent structure-based ML approach (arXiv:2507.01913, 2025) achieved 82.4% accuracy on FM vs. FiM classification across 5,741 binary and ternary compounds using LightGBM with structural descriptors. Lu et al. (2022) achieved ~90% accuracy for 2D materials using random forest with SHAP-based interpretability. Our model classifies ordering as one of four classes (NM/FM/FiM/AFM), informed by both the ordering-specific node projections and the site moment statistics, leveraging the physical relationship between local moment patterns and global magnetic order.

### Magnetic Moment Prediction

Nguyen et al. (2023) benchmarked CGCNN, MEGNet, and random forest models for predicting magnetic moments from the Materials Project, finding that random forests with ~100 stochastic descriptors performed comparably to graph networks. Wines and Choudhary (2023) applied ALIGNN to predict local magnetic moments per atomic site in 2D van der Waals magnets. As noted above, CHGNet (Deng et al., 2023) predicts per-atom moments as an auxiliary target. Our model predicts per-site moments via a dedicated site moment head, with the aggregated statistics serving as physically motivated intermediate features for downstream crystal-level predictions.

## 4. Magnetic Materials Databases

Our unified dataset pipeline merges multiple public sources with complementary coverage.

The **Materials Project** (Jain et al., 2013) provides DFT-computed formation energies, band gaps, and magnetic moments for >150k inorganic compounds. Systematic magnetic ordering workflows (Horton et al., 2019; Frey et al., 2020) computed >27,000 unique magnetic orderings for >3,000 transition metal oxides, but magnetic ground-state enumeration remains incomplete across the full database.

**JARVIS-DFT** (Choudhary et al., 2020) contains ~40,000 3D materials with formation energies, band gaps, elastic constants, and magnetic moments, plus ~1,000 2D materials.

**MAGNDATA** (Gallego et al., 2016) on the Bilbao Crystallographic Server provides >2,000 experimentally determined magnetic structures described under magnetic space groups, with detailed moment vectors. These entries carry Neel temperatures for antiferromagnets and provide our highest-confidence structure-matched experimental labels for transition temperature training.

**NEMAD** (Itani et al., 2025) is a recent experiment-based magnetic materials database with 67,573 entries constructed using large language models applied to the literature. It contains chemical compositions, magnetic phase transition temperatures, and structural details. ML models trained on NEMAD achieved 90% accuracy for FM/AFM/NM classification and Tc prediction with R^2 = 0.87. NEMAD provides valuable formula-level Tc/TN labels that we use as hint overlays when structure-matched labels are unavailable.

The **NOVAMAG** database (Nieves et al., 2019) specifically targets permanent magnet development, containing theoretical and experimental data on magnetocrystalline anisotropy energy, exchange parameters, Curie temperature, and energy products for novel magnetic phases.

Our dataset pipeline implements structure-aware deduplication across these sources and distinguishes between structure-matched labels (used as ground truth) and formula-level labels (used as hints), reflecting the different confidence levels appropriate for each.

## 5. GNoME and Large-Scale Screening of Predicted Crystals

Merchant et al. (2023) introduced **GNoME** (Graph Networks for Materials Exploration), using GNN-based active learning to predict 2.2 million new crystal structures, of which ~380,000 were assessed as thermodynamically stable. Over 736 of these have been independently verified experimentally. Critically, GNoME assumed ferromagnetic spin initialization for all materials---systematic exploration of magnetic ground states was computationally prohibitive at scale. This means the magnetic properties of GNoME candidates are largely undetermined.

Subsequent work has begun screening GNoME for specific functional applications. **Energy-GNoME** (De Angelis et al., 2025) identified 13,057 thermoelectric candidates, 4,259 perovskite photovoltaic candidates, and 21,243 battery cathode candidates from the GNoME stable set, using ML classifiers and regressors. However, no published work has systematically screened GNoME for magnetic properties or permanent magnet candidates.

Our work fills this gap by running a trained multitask magnetic GNN over GNoME candidate structures, producing predictions of magnetic ordering, moment, stability, and transition temperature, then validating top hits with DFT.

## 6. The Rare-Earth-Free Permanent Magnet Challenge

The search for rare-earth-free permanent magnets is motivated by the dominance of Nd2Fe14B (theoretical (BH)_max ~ 512 kJ/m^3, Tc ~ 585 K) and SmCo5 (Tc ~ 1000 K) in high-performance applications, combined with critical supply chain concentration: China controls ~91% of global rare-earth separation capacity, with escalating export restrictions since 2025 (IEA, 2025; U.S. DOE, 2022). Coey (2012) identified a persistent "magnet gap" between low-cost ferrites ((BH)_max < 38 kJ/m^3) and expensive rare-earth magnets ((BH)_max > 200 kJ/m^3), with no commercially viable material filling the intermediate range.

### Computational Screening Campaigns

High-throughput computational searches have explored several structural families. Sanvito et al. (2017) screened 236,115 Heusler alloy prototypes using DFT, identifying 248 stable compounds and experimentally synthesizing two new magnets (Co2MnTi, Mn2PtPd). Korner et al. (2016, 2019) screened 1,280 ThMn12-type phases for rare-earth-lean intermetallics, finding promising NdFe12X compounds. Vishina et al. (2020, 2021) used high-throughput DFT with tailored search criteria, predicting Co3Mn2Ge as a new permanent magnet candidate (predicted K1 = 1.44 MJ/m^3, Tc = 700 K), though experimental synthesis showed reduced values due to site disorder. Khmelevskyi et al. (2022) investigated Fe2C and Mn2(W/Mo)B4 systems through data-mining search.

### ML-Accelerated Magnet Discovery

More recently, ML methods have accelerated the screening pipeline. Balasubramanian et al. (2022) used an ML-guided adaptive feedback framework integrating ML screening, genetic algorithms, DFT, and experimental synthesis to discover and synthesize Fe3CoB2 (K1 = 1.2 MJ/m^3, Js = 1.39 T) in just days. Halder et al. (2025) combined M3GNet structural relaxation with CGCNN screening to identify Fe6CoB2 from ~48,000 FeCo-based ternary candidates, predicting exceptional properties (K1 = 1.76 MJ/m^3, Ms > 1.3 T, Tc > 600 K). An Fe-Co-C screening (APL Machine Learning, 2024) used CGCNN to screen ~1 million substitutional structures, identifying five metastable compounds with Js > 1.0 T and K1 > 1.0 MJ/m^3. The LiFe6Ge4 (MFe6X4) system was predicted as a "gap magnet" (MAE = 1.78 MJ/m^3, Tc = 620 K), but experimental realization showed much lower magnetic performance, highlighting the importance of validating ML-identified candidates with careful DFT and experiment (Science and Technology of Advanced Materials, 2025).

### Fe-Co Systems and Fe6Co2Ge Context

Binary FeCo alloys have the highest known saturation magnetization among transition metals (~2.45 T near equiatomic composition, Tc ~ 1200 K), but cubic bcc FeCo has negligible magnetocrystalline anisotropy. Approaches to induce anisotropy include epitaxial tetragonal distortion (Mao et al., 2017), VN doping for bct stabilization (Ener et al., 2019), and ternary alloying to break cubic symmetry. Co2FeGe has been studied as a half-metallic Heusler compound for spintronics, but Heusler structures are typically cubic and unsuitable for permanent magnets. To our knowledge, the specific composition Fe6Co2Ge in the trigonal P3m1 structure has not been previously reported or studied for permanent magnet applications, making it a novel candidate identified through our screening pipeline.

### Magnetic Anisotropy Calculation

Magnetocrystalline anisotropy energy (MAE) is typically computed via the magnetic force theorem (Daalderop et al., 1995): band-energy differences between magnetization directions from non-self-consistent SOC calculations, starting from a converged scalar-relativistic ground state. This approach is significantly faster than full self-consistent SOC total-energy differences and allows atom-resolved decomposition of anisotropy contributions. For 3d transition metals where SOC is weak, force-theorem and self-consistent approaches give very similar results. Our validation pipeline uses this force-theorem approach for first-pass MAE screening of top candidates.

---

## Key References

### Crystal Graph Neural Networks

- Xie, T. & Grossman, J. C. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. *Phys. Rev. Lett.* **120**, 145301 (2018).
- Chen, C. et al. Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals. *Chem. Mater.* **31**, 3564--3572 (2019).
- Choudhary, K. & DeCost, B. Atomistic Line Graph Neural Network for Improved Materials Property Predictions. *npj Comput. Mater.* **7**, 185 (2021).
- Schutt, K. T. et al. SchNet -- A Deep Learning Architecture for Molecules and Materials. *J. Chem. Phys.* **148**, 241722 (2018).
- Gasteiger, J. et al. Directional Message Passing for Molecular Graphs. *ICLR* (2020).
- Schutt, K. T. et al. Equivariant Message Passing for the Prediction of Tensorial Properties and Molecular Spectra. *ICML*, PMLR **139** (2021).
- Chen, C. & Ong, S. P. A Universal Graph Deep Learning Interatomic Potential for the Periodic Table. *Nat. Comput. Sci.* **2**, 718--728 (2022).
- Deng, B. et al. CHGNet as a Pretrained Universal Neural Network Potential for Charge-Informed Atomistic Modelling. *Nat. Mach. Intell.* **5**, 1031--1041 (2023).
- Batatia, I. et al. MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields. *NeurIPS* **35** (2022).
- Batatia, I. et al. A Foundation Model for Atomistic Materials Chemistry. *J. Chem. Phys.* **163**, 184110 (2025).

### Multitask Learning

- Sanyal, S. et al. MT-CGCNN: Integrating Crystal Graph Convolutional Neural Network with Multitask Learning for Material Property Prediction. arXiv:1811.05660 (2018).
- Lyons, R. et al. Scalable Training of Trustworthy and Energy-Efficient Predictive Graph Foundation Models for Atomistic Materials Modeling: A Case Study with HydraGNN. arXiv:2406.12909 (2024).

### Magnetic Property Prediction

- Nelson, J. & Sanvito, S. Predicting the Curie temperature of ferromagnets using machine learning. *Phys. Rev. Mater.* **3**, 104405 (2019).
- Court, S. J. & Cole, J. M. Auto-generated materials database of Curie and Neel temperatures via semi-supervised relationship extraction. *Sci. Data* **5**, 180111 (2018).
- Singh, R. P. et al. Physics-Informed Machine-Learning Prediction of Curie Temperatures and Its Promise for Guiding the Discovery of Functional Magnetic Materials. *Chem. Mater.* **35**, 6304--6316 (2023).
- Belot, J. F. et al. Machine Learning Predictions of High-Curie-Temperature Materials. *Appl. Phys. Lett.* (2023). arXiv:2307.06879.
- Kabiraj, A. et al. High-throughput discovery of high Curie point two-dimensional ferromagnetic materials. *npj Comput. Mater.* **6**, 35 (2020).
- Kabiraj, A. et al. Massive Monte Carlo simulations-guided interpretable learning of two-dimensional Curie temperature. *Patterns* **3**, 100Sr (2022).
- Orang, A. A. et al. GNN-based Curie temperature prediction. arXiv:2509.17464 (2025).
- Merker, J. et al. Machine learning magnetism classifiers from atomic coordinates. *iScience* **25**, 105192 (2022).
- Nguyen, K. D. et al. Prediction of large magnetic moment materials with graph neural networks and random forests. *Phys. Rev. Mater.* **7**, 044407 (2023).
- Wines, D. et al. Predicting Magnetic Properties of van der Waals Magnets using Graph Neural Networks. NIST (2023).

### Databases

- Jain, A. et al. Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. *APL Mater.* **1**, 011002 (2013).
- Horton, M. K. et al. High-throughput prediction of the ground-state collinear magnetic order of inorganic materials using Density Functional Theory. *npj Comput. Mater.* **5**, 64 (2019).
- Frey, N. C. et al. High-throughput search for magnetic and topological order in transition metal oxides. *Sci. Adv.* **6**, eabd1076 (2020).
- Choudhary, K. et al. The joint automated repository for various integrated simulations (JARVIS) for data-driven materials design. *npj Comput. Mater.* **6**, 173 (2020).
- Gallego, S. V. et al. MAGNDATA: towards a database of magnetic structures. I. The commensurate case. *J. Appl. Crystallogr.* **49**, 1750--1776 (2016).
- Itani, S. et al. The northeast materials database for magnetic materials. *Nat. Commun.* **16**, 9415 (2025).
- Nieves, P. et al. Database of novel magnetic materials for high-performance permanent magnet development. *Comput. Mater. Sci.* **168**, 188--202 (2019).

### GNoME and Screening

- Merchant, A. et al. Scaling deep learning for materials discovery. *Nature* **624**, 80--85 (2023).
- De Angelis, P. et al. Energy-GNoME: A Living Database of Selected Materials for Energy Applications. *Energy AI* (2025). arXiv:2411.10125.

### Rare-Earth-Free Permanent Magnets

- Coey, J. M. D. Permanent magnets: Plugging the gap. *Scr. Mater.* **67**, 524--529 (2012).
- Skomski, R. Magnetic anisotropy -- How much is enough for a permanent magnet? *Scr. Mater.* **112**, 3--8 (2016).
- Sanvito, S. et al. Accelerated discovery of new magnets in the Heusler alloy family. *Sci. Adv.* **3**, e1602241 (2017).
- Korner, W. et al. Theoretical screening of intermetallic ThMn12-type phases for new hard-magnetic compounds with low rare earth content. *Sci. Rep.* **6**, 24686 (2016).
- Vishina, A. et al. High-throughput and data-mining approach to predict new rare-earth free permanent magnets. *Phys. Rev. B* **101**, 094407 (2020).
- Vishina, A. et al. Data-driven design of a new class of rare-earth free permanent magnets. *Acta Mater.* **212**, 116913 (2021).
- Khmelevskyi, S. et al. Fe2C- and Mn2(W/Mo)B4-based rare-earth-free permanent magnets as a result of the high-throughput and data-mining search. *Mater. Res. Lett.* **10**, 670--676 (2022).
- Balasubramanian, B. et al. Accelerating the discovery of novel magnetic materials using machine learning-guided adaptive feedback. *PNAS* **119**, e2204485119 (2022).
- Halder, A. et al. Machine learning-driven discovery of hard magnetic materials using high-throughput computation and screening. *Acta Mater.* **297** (2025).
- Fe-Co-C ML screening. *APL Machine Learning* **2**, 046103 (2024).
- Ener, S. et al. Stabilisation of tetragonal FeCo structure with high magnetic anisotropy by the addition of V and N elements. *Sci. Rep.* **9**, 3169 (2019).
- Daalderop, G. H. O. et al. Validity of the force theorem for magnetocrystalline anisotropy. *J. Magn. Magn. Mater.* **148**, 99 (1995).
- Baglama, N. et al. Predicting the Curie temperature of magnetic materials with automated calculations across chemistries and structures. *Phys. Rev. Mater.* **8**, 114417 (2024).
