# Websearch Report — Stream `d08`, Batch 1

**Stream**: d08 (new / totally-new-idea, ANCHORLESS — bar is the card's `expected_falsification`)
**Batch**: 1
**Total iterations**: 3 (2 search iterations + 1 closing ENOUGH turn)
**Total WebSearch calls**: 6
**Total WebFetch calls**: 0 (WebFetch unavailable — see Tooling note)
**Cap hit**: no (3 of max 5 iterations)
**kkanbu unreachable events**: 0

## Tooling note
WebFetch is globally redirected to context-mode `ctx_fetch_and_index`, which is NOT enabled in this
subagent's tool context (both `ToolSearch` and every `mcp__...ctx_*` tool return "No such tool
available"). Deep single-paper fetches were therefore impossible; all findings derive from
WebSearch result snippets/abstracts. No fabricated content — every citation is a real URL returned
by WebSearch.

## kkanbu's territory pick
kkanbu rejected "pick a new paradigm name" framing and committed to the **structural
density-invariance** thesis: the train-δ=0.04 → test-δ=0.16 OOD gap must be closed by a *learned
invariant baked into the representation*, via an **auxiliary encoder/objective wrapping the frozen
(512,256,128) core MLP** — explicitly NOT by data coverage (training distribution is fixed by
design). This sits in §12.6's "generative/auxiliary" territory but is a genuinely new angle
(density-invariance objective), distinct from the 5 paradigm streams and from the existing
learned-bias LIDAR-Attention baseline.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- "density-invariant / count-invariant set representation point cloud deep learning"
- "distributional shift generalization geometric / structural inductive bias navigation"
- "normalized / scale-invariant occupancy representation LIDAR local density"

**Search resolution** (see iteration_1.md):
- Term 1 → density-invariant encoders found.
  - Key finding: GCL (Group-wise Contrastive Learning) forces features at one location to be
    invariant across point densities; Invaria does it via next-resolution prediction; PointConv
    KDE-reweights filters for non-uniform density. [cite: ar5iv.labs.arxiv.org/html/2307.09788;
    arxiv.org/html/2605.15923v1; arxiv.org/pdf/2509.12452]
- Term 2 → structural OOD navigation.
  - Key finding: modular actor/critic generalizes OOD better than holistic (EKF-like beliefs);
    field consensus that OOD "cannot be achieved by simply increasing data." [cite:
    pmc.ncbi.nlm.nih.gov/articles/PMC11259174/; arxiv.org/abs/2502.20499]
- Term 3 → mostly DEAD END (SLAM/volumetric mapping, not policy-input density normalization).
  [cite: arxiv.org/pdf/1910.11147 (DCT Maps), arxiv.org/html/2403.02280v1]

### Turn 2
**kkanbu asked for** (two load-bearing checks + an ablation question):
- "contrastive invariance auxiliary loss reinforcement learning policy generalization"
- "generating multi-density point cloud positive pairs by subsampling single-density scans"
- "density-reweighted point cloud encoder ablation versus learned density features OOD"

**Search resolution** (see iteration_2.md):
- Term 1 → CONFIRMED contrastive-invariance transfers to control.
  - Key finding: Contrastive-RL family (InfoNCE/MI aux objectives) confers invariances & OOD
    robustness in control; ADAT/C2RL minimize invariance aux losses inside a closed control loop.
    [cite: emergentmind.com/topics/contrastive-reinforcement-learning;
    sciencedirect.com/.../S0925231221019500; journals.plos.org/.../pone.0265456;
    pmc.ncbi.nlm.nih.gov/articles/PMC10222541/]
- Term 2 → CONFIRMED cheap single-scene positive pairs.
  - Key finding: DepthContrast augments a single scan; PointContrast uses two views of one scan;
    Poisson-disk subsampling decimates a single cloud — positives manufacturable from the fixed
    δ=0.04 set, no curriculum. [cite: mdpi.com/2072-4292/16/21/3984; arxiv.org/pdf/2301.07283;
    arxiv.org/abs/2311.17604]
- Term 3 → mechanism B is real (Density-Aware Convolution re-weights kernels by point density;
    DANCE density-agnostic net), but NO prior work A/B's KDE-reweighting vs learned density
    features for OOD → that separation is genuinely OPEN. [cite: arxiv.org/abs/1910.05909;
    arxiv.org/html/2511.07978; arxiv.org/pdf/2601.12261]

### Turn 3 (closing)
**kkanbu returned ENOUGH** (verbatim in iteration_3.md). Committed to **mechanism A only** for
batch 1 (contrastive density-invariance auxiliary loss, frozen architecture) over the A+B fusion,
to avoid confounding two interventions and keep the result mechanistically explainable. Reserved
mechanism B (KDE-reweighting) for its own clean single-variable slot in a later batch.

## Citations summary (deduplicated)
- [Liu et al. 2023] "Density-invariant Features for Distant Point Cloud Registration (GCL)" — https://ar5iv.labs.arxiv.org/html/2307.09788 — iteration_1 (Term 1)
- [Invaria 2026] "Learning Scale and Density Invariance via Next-Resolution Prediction" — https://arxiv.org/html/2605.15923v1 — iteration_1 (Term 1)
- [Survey 2025] "Deep learning for 3D point cloud processing (PointConv KDE reweighting)" — https://arxiv.org/pdf/2509.12452 — iteration_1 (Term 1)
- [ScienceDirect 2022] "Learning isometry-invariant representations for point cloud analysis" — https://www.sciencedirect.com/science/article/abs/pii/S0031320322005672 — iteration_1 (Term 1)
- [Science Advances 2024] "Inductive biases of neural network modularity in spatial navigation" — https://pmc.ncbi.nlm.nih.gov/articles/PMC11259174/ (also https://www.science.org/doi/10.1126/sciadv.adk1256) — iteration_1 (Term 2)
- [CVPR 2025] "Data Distributional Properties As Inductive Bias for Systematic Generalization" — https://arxiv.org/abs/2502.20499 — iteration_1 (Term 2)
- [Grid-to-Graph 2021] "Flexible Spatial Relational Inductive Biases for RL" — https://arxiv.org/pdf/2102.04220 — iteration_1 (Term 2)
- [DCT Maps 2019] "Compact Differentiable Lidar Maps Based on the Cosine Transform" — https://arxiv.org/pdf/1910.11147 — iteration_1 (Term 3)
- [Contrastive RL survey] "Contrastive Reinforcement Learning" — https://www.emergentmind.com/topics/contrastive-reinforcement-learning — iteration_2 (Term 1)
- [ScienceDirect 2021] "Integrating contrastive learning with dynamic models for RL from images" — https://www.sciencedirect.com/science/article/abs/pii/S0925231221019500 — iteration_2 (Term 1)
- [PLOS One] "Action-driven contrastive representation for reinforcement learning (ADAT)" — https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0265456 — iteration_2 (Term 1)
- [C2RL] "Convolutional-Contrastive Learning for RL via Self-Pretraining" — https://pmc.ncbi.nlm.nih.gov/articles/PMC10222541/ — iteration_2 (Term 1)
- [CLOUDSPAM / DepthContrast] "Contrastive Learning On Unlabeled Data ... Aggregated Point Clouds + MoCo" — https://www.mdpi.com/2072-4292/16/21/3984 — iteration_2 (Term 2)
- [PointContrast pre-training] "Contrastive Self-Supervised Pre-Training of Point Cloud Segmentation with Image Data" — https://arxiv.org/pdf/2301.07283 — iteration_2 (Term 2)
- [Poisson-disk 2023] "Revisiting Poisson-disk Subsampling for Massive Point Cloud Decimation" — https://arxiv.org/abs/2311.17604 — iteration_2 (Term 2)
- [Density-Aware Conv 2019] "Density-Aware Convolutional Networks ... Airborne LiDAR Classification" — https://arxiv.org/abs/1910.05909 — iteration_2 (Term 3)
- [DANCE 2025] "Density-Agnostic and Class-Aware Network for Point Cloud Completion" — https://arxiv.org/html/2511.07978 — iteration_2 (Term 3)
- [DALD-PCAC] "Density-Adaptive Learning Descriptor for Point Cloud Lossless Attribute Compression" — https://arxiv.org/pdf/2601.12261 — iteration_2 (Term 3)

## Dead ends
- "scale-invariant occupancy representation LIDAR local density normalization" (Turn 1, Term 3) →
  returned SLAM / volumetric occupancy mapping / implicit localization, none addressing
  policy-input density robustness for OOD. Occupancy "normalization" in this literature is for
  map-building, not for closing a control-policy OOD gap.
- No paper directly A/B-tests hand-built KDE density-reweighting vs purely-learned density
  features for OOD — not a dead end so much as an OPEN question (kkanbu reserved it for a future
  isolated slot).

## For the brainstormer
- **Slot direction (kkanbu-committed)**: a **contrastive density-invariance auxiliary loss**
  ("mechanism A") wrapping the **frozen (512,256,128) core MLP** — architecture untouched. This is
  the d08 batch-1 proposal kkanbu commits to; NOT the A+B fusion (deliberately deferred to avoid
  confounding).
- **Positive-pair recipe (cheap, no curriculum)**: positives = the δ=0.04 training scene vs a
  **stochastically decimated/duplicated obstacle (or LIDAR-return) view of the SAME scene**;
  manufactured by subsampling the fixed δ=0.04 set (DepthContrast / PointContrast / Poisson-disk
  decimation precedent). Respects the immutable fixed-training-distribution / no-curriculum rule —
  the decimation is an *augmentation of a single scene*, not a training-distribution shift.
- **Critical design detail to nail before building**: forest "density" is obstacle COUNT, not raw
  3D point density. The decimation analog must operate on obstacles / LIDAR beam returns, not on a
  raw point cloud. The brainstormer should specify exactly what gets decimated to form the
  positive view.
- **Cleanest single-variable falsifier (kkanbu's)**: frozen core + contrastive-invariance auxiliary
  vs the **learned-bias LIDAR-Attention baseline**, identical everything else, single train
  density, six-density weighted-composite eval (OOD densities weighted heaviest). The ONE variable
  is presence/absence of the invariance auxiliary → isolates whether *structural invariance* (not
  capacity or incidental exposure) drives surviving generalization. Good `expected_falsification`
  seed: "if the invariance auxiliary does not beat the LIDAR-Attention baseline on the
  OOD-weighted composite (outside seed CI), structural contrastive invariance does not explain
  density generalization here."
- **Established-in-control evidence (de-risks the bet)**: contrastive-invariance auxiliary losses
  are a working pattern in RL/control (Contrastive-RL, ADAT, C2RL) — this is not an untested
  transfer from registration.
- **Reserved for a later d08 batch (do NOT stack now)**: mechanism B (PointConv/KDE
  density-reweighted encoder) as its own single-variable slot — the KDE-reweight-vs-learned-density
  OOD comparison is genuinely open in the literature and is the most interesting downstream test.
