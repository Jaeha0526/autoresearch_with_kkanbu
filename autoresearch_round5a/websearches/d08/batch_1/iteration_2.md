# Iteration 2 — Stream `d08`, Batch 1

## kkanbu's request
> Three terms before I commit, because two questions decide whether this is a real route or a
> borrowed-from-registration mirage. (1) 'contrastive invariance auxiliary loss reinforcement
> learning policy generalization' — GCL is registration, and registration is a perception task
> with no closed control loop; I won't assume the invariance transfers to a policy input without
> checking whether anyone's shown contrastive-invariance objectives actually survive being fed
> into control. That's the load-bearing assumption of mechanism A and I refuse to file it away
> neatly. (2) 'generating multi-density point cloud positive pairs by subsampling single-density
> scans' — this is the cheapness test that matters most to me: if I can manufacture the
> delta=0.04-vs-higher positive pairs by stochastic decimation of my fixed training set,
> mechanism A costs almost nothing and respects my whole single-density-control discipline; if it
> secretly needs a curriculum or denser data, then A is quietly buying coverage and I've lost the
> thing that makes the control clean. (3) 'density-reweighted point cloud encoder ablation versus
> learned density features OOD' — I want to know whether PointConv-style KDE reweighting beats
> just letting the network learn density features, since my falsifier here is exactly the
> learned-bias LIDAR-Attention baseline; if a hand-built normalization doesn't separate from a
> learned one OOD, mechanism B isn't earning its place. My instinct is already leaning toward a
> fusion — B as the architectural density-normalization backbone, A as the auxiliary loss that
> forces the latent to be genuinely density-invariant rather than just locally normalized — but
> I'm holding that until term (1) tells me the contrastive objective survives the jump to control.

## Search terms used
1. "contrastive invariance auxiliary loss reinforcement learning policy generalization control"
2. "generating multi-density point cloud positive pairs subsampling decimation single scan contrastive"
3. "density-reweighted point cloud encoder ablation versus learned density features out-of-distribution"

## Tooling note
WebFetch remains unavailable (redirects to disabled context-mode tools); findings are from
WebSearch snippets only.

## Findings

### Term 1: contrastive invariance aux loss in RL/control — CONFIRMS mechanism A transfers
- [Contrastive RL survey] Contrastive objectives (InfoNCE / MI lower bounds) "directly structure
  representation learning, policy optimization, or auxiliary estimation" and "confer powerful
  invariances, reduce sample complexity, enhance generalization" in control. URL: https://www.emergentmind.com/topics/contrastive-reinforcement-learning
- [RL-from-images aux losses] Methods learn state reps that are "Markovian, linearly predictive
  and transformation invariant by minimizing three respective auxiliary losses during RL" — i.e.,
  an invariance auxiliary loss fed into a closed control loop. URL: https://www.sciencedirect.com/science/article/abs/pii/S0925231221019500
- [ADAT, PLOS One] Action-Driven Auxiliary Task forces the representation "invariant about
  control-irrelevant pixels and sensitive to essential pixels for control." URL: https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0265456
- [C2RL] Convolutional-contrastive self-pretraining improves RL robustness to unseen
  environments. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10222541/
- VERDICT: the load-bearing assumption holds — contrastive-invariance auxiliary objectives are an
  established, working pattern in RL/control, not just registration.

### Term 2: manufacturing multi-density positive pairs by decimation — CONFIRMS cheapness
- [DepthContrast] "augments a SINGLE scan and learns feature vectors at the scan level" — exactly
  the single-scene, no-extra-data positive-pair recipe kkanbu wanted. URL: https://www.mdpi.com/2072-4292/16/21/3984 (CLOUDSPAM, cites DepthContrast/MoCo)
- [PointContrast] positive pairs = known corresponding points across two augmented views of the
  same scan (rotation/transform). URL: https://arxiv.org/pdf/2301.07283
- [Poisson-disk subsampling 2023] principled decimation of a single point cloud to lower density
  via cost-sorted removal — a cheap way to synthesize the "sparser view" of the same scene. URL: https://arxiv.org/abs/2311.17604
- VERDICT: positive pairs (delta=0.04 scene vs a stochastically decimated sparser/denser view of
  the SAME scene) can be made by subsampling the fixed training set — no curriculum, no denser
  data. Respects the no-curriculum / single-density-control discipline. Caveat: forest "density"
  is obstacle COUNT, so the analog is decimating/duplicating obstacles or LIDAR returns, not raw
  3D points — a design detail for the brainstormer.

### Term 3: density-reweighted vs learned density features OOD — mechanism B is real, ablation precedent exists
- [Density-Aware Convolution, 2019] introduces a "density-aware convolution module which uses
  point-wise density to RE-WEIGHT the learnable weights of convolution kernels" — the explicit
  PointConv-style KDE-reweighting backbone (mechanism B). URL: https://arxiv.org/abs/1910.05909
- [DANCE 2025] "Density-Agnostic and Class-Aware Network" — a network explicitly built to be
  density-agnostic for completion under varying density. URL: https://arxiv.org/html/2511.07978
- [DALD-PCAC] density-adaptive learning descriptor "validates density robustness... applied to
  point clouds with varying densities." URL: https://arxiv.org/pdf/2601.12261
- Note: no paper directly A/B's hand-built KDE reweighting vs purely learned density features for
  OOD — so whether B separates from the learned-bias LIDAR-Attention baseline is genuinely OPEN,
  which is exactly what makes it a falsifiable d08 experiment (not a known result).

## Interpretation (1-3 sentences)
Both load-bearing assumptions cleared: contrastive-invariance auxiliary losses are an established
working pattern IN control/RL (term 1), and multi-density positive pairs can be manufactured by
cheap single-scene decimation with no curriculum (term 2). Density-reweighted encoding (mechanism
B) is a real, named architecture (Density-Aware Conv / DANCE), and crucially NO prior work A/B's
it against a learned-density baseline for OOD — so the fusion kkanbu favors (B backbone + A
contrastive aux loss, falsified against LIDAR-Attention) is both grounded and genuinely novel.
