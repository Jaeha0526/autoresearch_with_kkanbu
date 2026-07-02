# Iteration 1 — Stream `d08`, Batch 1

## kkanbu's request
> The framing that grabs me is right there in the baseline: it relies on learned bias
> rather than structural density-invariance. That's the whole game for me. The density
> OOD gap isn't a coverage problem I can train my way out of with more variety — training
> distribution is fixed at delta=0.04 by design, which is exactly the kind of deliberate
> constraint I'd impose anyway as a control. So surviving generalization to delta=0.16 has
> to come from a genuinely learned invariant, not from the network having seen enough. That
> tells me the most promising NEW direction is whatever bakes density-invariance into the
> representation *structurally* — an auxiliary encoder that makes the policy's input look
> the same whether the forest is sparse or dense. Set-attention over the 64-beam ring is
> interesting only insofar as it can be made permutation- and count-invariant to obstacles;
> a world model is interesting only if its latent is forced to be density-equivariant. So my
> search isn't really for a new paradigm name, it's for the structural mechanism.
>
> Three terms I'd run: (1) "density-invariant / count-invariant set representation point
> cloud deep learning" — to find encoders that don't smuggle in obstacle-count bias; (2)
> "distributional shift generalization geometric / structural inductive bias navigation" —
> to see who's solved OOD by structure rather than augmentation; (3) "normalized /
> scale-invariant occupancy representation LIDAR local density" — because the cheapest route
> to the invariant circuit might be a clever observation transform feeding the frozen core,
> which is exactly the lever I prefer over architecture. If those come back thin, my instinct
> is the experiment slot is an auxiliary density-normalizing LIDAR encoder feeding the core
> MLP — that's the structural-invariance bet, and it's the one I can falsify cleanly against
> the learned-bias baseline.

## Search terms used
1. "density-invariant count-invariant set representation point cloud deep learning"
2. "out-of-distribution generalization structural geometric inductive bias navigation policy"
3. "scale-invariant occupancy representation LIDAR local density normalization robot navigation"

## Tooling note
WebFetch is globally redirected to context-mode `ctx_fetch_and_index`, which is NOT enabled
in this subagent's tool context (ToolSearch and all `ctx_*` tools return "No such tool
available"). Deep-fetch of individual papers was therefore impossible; findings below are
drawn from WebSearch result snippets/abstracts only. This is noted in report.md top matter.

## Findings

### Term 1: "density-invariant count-invariant set representation point cloud deep learning"
- [Liu et al. 2023] "Density-invariant Features for Distant Point Cloud Registration" — proposes
  **Group-wise Contrastive Learning (GCL)**: samples the SAME spatial location at multiple
  densities, forms a positive group, and applies a contrastive loss so features at a location
  are invariant to point density. Directly transferable as an auxiliary objective on a LIDAR
  encoder. URL: https://ar5iv.labs.arxiv.org/html/2307.09788
- [Invaria 2026] "Invaria: Learning Scale and Density Invariance in Point Clouds via
  Next-Resolution Prediction" — an encoder that learns scale/density-invariant features via
  **next-resolution prediction + receptive-field calibration**, aligning latents that stay
  robust as resolution/scale shift. Self-supervised auxiliary objective. URL: https://arxiv.org/html/2605.15923v1
- [Wu et al. PointConv] cited in survey — **kernel density estimation reweights filters** to
  handle non-uniform sampling, giving translation- + permutation-invariance for varying-density
  point clouds. A built-in density-normalization mechanism. URL: https://arxiv.org/pdf/2509.12452
- [Isometry-invariant repr. 2022] "Learning isometry-invariant representations for point cloud
  analysis" — structural invariance to rigid transforms (adjacent but less on-target). URL: https://www.sciencedirect.com/science/article/abs/pii/S0031320322005672

### Term 2: "out-of-distribution generalization structural geometric inductive bias navigation policy"
- [Sci. Adv. 2024] "Inductive biases of neural network modularity in spatial navigation" —
  **modular critic/actor generalizes OOD better than holistic**, by letting the actor learn
  EKF-like belief states that stay accurate under perturbation; structural separation as the
  generalization lever. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11259174/ (also https://www.science.org/doi/10.1126/sciadv.adk1256)
- [CVPR 2025] "Data Distributional Properties As Inductive Bias for Systematic Generalization" —
  dataset diversity induces disentanglement; lower Normalized Mutual Information yields more
  parallel (analogy-capable) representations and better systematic generalization. URL: https://arxiv.org/abs/2502.20499
- [Grid-to-Graph 2021] "Flexible Spatial Relational Inductive Biases for RL" — converting grid
  obs to graph relations as a spatial inductive bias for RL generalization. URL: https://arxiv.org/pdf/2102.04220
- General theme echoed across results: **OOD generalization "cannot generally be achieved by
  simply increasing the amount of data"** — must come from structure/composition. This validates
  kkanbu's framing.

### Term 3: "scale-invariant occupancy representation LIDAR local density normalization robot navigation"
- Mostly **off-target**: results were SLAM / large-scale volumetric occupancy mapping
  (LiDAR-Visual-Inertial SLAM, SLIM, IR-MCL implicit localization), not policy-input density
  normalization. Useful only as a weak signal that "occupancy normalization" is studied for
  mapping, not for OOD policy robustness.
- [DCT Maps 2019] "Compact Differentiable Lidar Maps Based on the Cosine Transform" — a
  differentiable, compact LIDAR map representation; tangentially relevant as a fixed analytic
  obs transform. URL: https://arxiv.org/pdf/1910.11147
- Net: term 3 is largely a dead end for the structural-invariance bet; the actionable mechanisms
  came from term 1 (density-invariant encoders) and term 2 (modular structure).

## Interpretation (1-3 sentences)
The literature strongly supports kkanbu's thesis: density-invariance is achievable as a
*structural/representational* property, and the two cleanest transferable mechanisms are (a) a
**contrastive density-invariance auxiliary loss** (GCL: same location at sparse vs dense forest
should map to the same latent) and (b) **density-reweighted encoding** (PointConv-style KDE
normalization) — both implementable as an auxiliary LIDAR encoder feeding the immutable
(512,256,128) core MLP. Occupancy/SLAM-style "normalization" (term 3) does not address policy OOD
and is a dead end.
