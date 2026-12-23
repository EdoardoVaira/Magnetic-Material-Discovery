# Introduction (Draft)

Permanent magnets are essential to modern technology. Electric vehicle motors, wind turbine generators, industrial actuators, and consumer electronics all depend on materials that sustain strong magnetic fields without an external power source. Today, the highest-performance permanent magnets are based on rare-earth intermetallics---primarily Nd2Fe14B and SmCo5---which combine high saturation magnetization, strong uniaxial magnetocrystalline anisotropy, and Curie temperatures above room temperature [1,2]. No other material class simultaneously matches all three properties.

This dominance creates a serious vulnerability. China controls approximately 91% of global rare-earth separation and refining capacity, and has imposed increasingly restrictive export controls since 2025 [3,4]. The resulting supply concentration threatens industries that depend on high-performance magnets, from automotive electrification to defense systems and renewable energy. Coey [1] identified a persistent "magnet gap" in the performance landscape: ferrite magnets offer energy products below 38 kJ/m^3 at low cost, while Nd-Fe-B magnets achieve over 200 kJ/m^3 at high cost, with no commercially viable material filling the intermediate range. Closing this gap with rare-earth-free or rare-earth-lean compositions is widely recognized as a strategic priority [1,5].

The search space is vast. Ternary and quaternary alloy systems alone span millions of candidate compositions, each admitting multiple crystal structures with distinct magnetic properties. First-principles density functional theory (DFT) can reliably predict ground-state magnetic ordering, magnetic moments, and thermodynamic stability for individual structures, and high-throughput DFT campaigns have successfully identified promising candidates in Heusler alloys [6], ThMn12-type phases [7], and various Fe-Co ternary systems [8,9,10]. However, DFT calculations remain computationally expensive---a single magnetic ground-state determination with spin-orbit coupling can require thousands of CPU-hours---limiting even large-scale campaigns to thousands or tens of thousands of structures. Properties such as Curie temperature require further calculations of exchange coupling parameters followed by Monte Carlo simulation, placing them beyond routine high-throughput reach.

Machine learning offers a way to scale beyond DFT. Crystal graph neural networks (GNNs) learn to predict materials properties directly from atomic structure [11,12,13], and recent universal models trained on large DFT datasets [14,15,16] have demonstrated broad chemical coverage across the periodic table. However, most crystal GNNs target thermodynamic stability (formation energy, energy above hull) or electronic properties (band gap), treating magnetic properties as secondary or absent. CHGNet [15] includes per-atom magnetic moments as an auxiliary regularization target, but does not predict magnetic ordering class or transition temperature. Composition-based models can predict Curie temperature from chemical formula alone [17,18], but cannot distinguish between polymorphs or leverage structural motifs that determine magnetic anisotropy and exchange interactions.

Meanwhile, recent advances in computational materials discovery have generated large databases of predicted crystal structures awaiting functional characterization. GNoME [19] used deep-learning-based active learning to predict 2.2 million new crystal structures, of which approximately 380,000 are assessed as thermodynamically stable. However, GNoME assumed ferromagnetic spin initialization for all materials---systematic determination of magnetic ground states was computationally prohibitive---leaving the magnetic properties of these candidates largely unknown. Subsequent work has screened GNoME candidates for thermoelectric, photovoltaic, and battery applications [20], but no systematic magnetic screening has been reported.

In this work, we present an end-to-end pipeline for discovering magnetic materials from large crystal structure databases. The pipeline has four stages: (1) construction of a unified magnetic dataset by merging multiple public sources with complementary label coverage; (2) training of a multitask periodic graph neural network that jointly predicts thermodynamic stability, electronic structure, magnetic ordering, site-level magnetic moments, bulk magnetization, and transition temperature from crystal structure alone; (3) large-scale screening of candidate structure sets; and (4) DFT validation of the most promising hits, including magnetic ground-state determination and first-pass magnetocrystalline anisotropy estimation.

The unified dataset merges records from the Materials Project [21], JARVIS [22], MAGNDATA [23], and NEMAD [24], applying structure-aware deduplication across sources. Each record may carry a different subset of labels---one source may provide formation energy and magnetic ordering but not transition temperature, while another provides experimentally determined transition temperatures but not DFT energetics. We handle this heterogeneity through masked multitask losses, allowing every record to contribute to the targets it has labels for without requiring imputation or discarding incomplete entries.

The model is a periodic graph neural network with equivariant scalar and vector message passing, following the design paradigm introduced by PaiNN [25]. Crystal structures are represented as graphs with atoms as nodes and interatomic bonds within a radial cutoff as edges, with Gaussian radial basis functions encoding distances and unit edge vectors encoding directions. The network maintains both rotation-invariant scalar features and rotation-equivariant vector features at each node, coupling them through gated message passing layers with residual connections. After message passing, node features are projected through separate pathways for structural, magnetic, and ordering tasks, then pooled via mean, max, and attention aggregation into graph-level representations. Dedicated output heads predict energy above hull, formation energy per atom, band gap, magnetic ordering class (NM/FM/FiM/AFM), per-site magnetic moments, bulk magnetization, and transition temperature. Critically, the per-site moment predictions are aggregated into physically motivated statistics---signed mean, absolute mean, standard deviation, maximum, positive and negative site fractions, and net cancellation---that serve as intermediate features for the ordering, magnetization, and transition temperature heads. This routing encodes the physical relationship between local moment structure and global magnetic behavior.

We apply this pipeline to screen candidate structures from the GNoME stable set. The screening produces, for each candidate, predictions of magnetic ordering probabilities, expected moment, thermodynamic stability indicators, and estimated transition temperature, enabling rapid triage of hundreds of thousands of structures down to a short list for DFT follow-up. We filter for rare-earth-free compositions with strong ferromagnetic or ferrimagnetic signatures, metallic character, and predicted stability near the convex hull.

As a first validated example, we report the identification of Fe6Co2Ge, a trigonal (P3m1) compound screened from GNoME as a strong ferromagnetic candidate with predicted moment of 1.98 mu_B/atom and predicted transition temperature of 459 K. DFT validation with Quantum ESPRESSO confirms that the ferromagnetic state is decisively favored over both nonmagnetic (by 423 meV/atom) and ferrimagnetic configurations, with a converged moment of 1.92 mu_B/atom in close agreement with the GNN prediction. A first-pass spin-orbit coupling calculation using the magnetic force theorem yields a large positive magnetocrystalline anisotropy energy of approximately 10.4 meV/cell (15.9 MJ/m^3) with easy axis along [001], suggesting Fe6Co2Ge as a rare-earth-free permanent magnet candidate warranting further investigation. To our knowledge, this composition in the P3m1 structure has not been previously reported for permanent magnet applications.

The main contributions of this work are:

1. **A unified magnetic materials dataset** merging multiple public sources (Materials Project, JARVIS, MAGNDATA, NEMAD) with structure-aware deduplication, heterogeneous label coverage, and distinct handling of structure-matched versus formula-level transition temperature labels.

2. **A multitask periodic crystal GNN** with equivariant message passing that jointly predicts stability, electronic, and magnetic properties through masked losses and structured information routing from site-level to crystal-level predictions.

3. **The first systematic magnetic screening of GNoME candidates**, producing magnetic ordering, moment, stability, and transition temperature predictions for a large set of predicted-stable crystal structures.

4. **DFT validation of Fe6Co2Ge** as a novel rare-earth-free ferromagnetic candidate with large predicted magnetocrystalline anisotropy, identified entirely through the ML screening pipeline.

The remainder of this paper is organized as follows. Section 2 reviews related work on crystal graph neural networks, machine learning for magnetic properties, magnetic materials databases, and computational searches for rare-earth-free permanent magnets. Section 3 describes the dataset construction, model architecture, training procedure, and screening workflow. Section 4 presents results on model performance, screening output, and DFT validation of Fe6Co2Ge. Section 5 discusses limitations, the gap between first-pass screening results and publication-grade claims, and directions for further work. Section 6 concludes.

---

## References (numbered for inline citations above)

[1] Coey, J. M. D. Permanent magnets: Plugging the gap. *Scr. Mater.* **67**, 524--529 (2012).

[2] Coey, J. M. D. Hard magnetic materials: A perspective. *IEEE Trans. Magn.* **47**, 4671 (2011).

[3] IEA. With new export controls on critical minerals, supply concentration risks become reality. Commentary (2025).

[4] U.S. DOE. Rare Earth Permanent Magnets Supply Chain Deep Dive Assessment (2022).

[5] Skomski, R. Magnetic anisotropy---How much is enough for a permanent magnet? *Scr. Mater.* **112**, 3--8 (2016).

[6] Sanvito, S. et al. Accelerated discovery of new magnets in the Heusler alloy family. *Sci. Adv.* **3**, e1602241 (2017).

[7] Korner, W. et al. Theoretical screening of intermetallic ThMn12-type phases for new hard-magnetic compounds with low rare earth content. *Sci. Rep.* **6**, 24686 (2016).

[8] Halder, A. et al. Machine learning-driven discovery of hard magnetic materials using high-throughput computation and screening. *Acta Mater.* **297** (2025).

[9] Fe-Co-C screening via CGCNN. *APL Machine Learning* **2**, 046103 (2024).

[10] Balasubramanian, B. et al. Accelerating the discovery of novel magnetic materials using machine learning-guided adaptive feedback. *PNAS* **119**, e2204485119 (2022).

[11] Xie, T. & Grossman, J. C. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. *Phys. Rev. Lett.* **120**, 145301 (2018).

[12] Choudhary, K. & DeCost, B. Atomistic Line Graph Neural Network for Improved Materials Property Predictions. *npj Comput. Mater.* **7**, 185 (2021).

[13] Chen, C. et al. Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals. *Chem. Mater.* **31**, 3564--3572 (2019).

[14] Chen, C. & Ong, S. P. A Universal Graph Deep Learning Interatomic Potential for the Periodic Table. *Nat. Comput. Sci.* **2**, 718--728 (2022).

[15] Deng, B. et al. CHGNet as a Pretrained Universal Neural Network Potential for Charge-Informed Atomistic Modelling. *Nat. Mach. Intell.* **5**, 1031--1041 (2023).

[16] Batatia, I. et al. MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields. *NeurIPS* **35** (2022).

[17] Nelson, J. & Sanvito, S. Predicting the Curie temperature of ferromagnets using machine learning. *Phys. Rev. Mater.* **3**, 104405 (2019).

[18] Court, S. J. & Cole, J. M. Auto-generated materials database of Curie and Neel temperatures via semi-supervised relationship extraction. *Sci. Data* **5**, 180111 (2018).

[19] Merchant, A. et al. Scaling deep learning for materials discovery. *Nature* **624**, 80--85 (2023).

[20] De Angelis, P. et al. Energy-GNoME: A Living Database of Selected Materials for Energy Applications. *Energy AI* (2025).

[21] Jain, A. et al. Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. *APL Mater.* **1**, 011002 (2013).

[22] Choudhary, K. et al. The joint automated repository for various integrated simulations (JARVIS) for data-driven materials design. *npj Comput. Mater.* **6**, 173 (2020).

[23] Gallego, S. V. et al. MAGNDATA: towards a database of magnetic structures. I. The commensurate case. *J. Appl. Crystallogr.* **49**, 1750--1776 (2016).

[24] Itani, S. et al. The northeast materials database for magnetic materials. *Nat. Commun.* **16**, 9415 (2025).

[25] Schutt, K. T. et al. Equivariant Message Passing for the Prediction of Tensorial Properties and Molecular Spectra. *ICML*, PMLR **139** (2021).
