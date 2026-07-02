# Iteration 1 — Stream `d07`, Batch 1

## Search rationale
The distinct-from-d06 angle most directly aimed at the dominant failure (OOD
high-density collapse) is **representation learning bolted onto a paradigm**: an
auxiliary LIDAR encoder / loss that produces a density-invariant feature for the
immutable core MLP. I probed three sub-angles: (1) auxiliary representation
learning for RL generalization under distribution shift; (2) permutation-invariant
PointNet-style LIDAR encoders that explicitly handle density variation; (3)
contrastive self-supervised auxiliary losses for OOD/domain generalization (cheap
to add to a BC or PPO objective).

NOTE: WebFetch is unavailable this session — every call is intercepted and
redirected to a context-mode plugin tool that does not exist
(`mcp__...ctx_fetch_and_index` → "No such tool available"). Findings below are
from WebSearch result snippets/abstracts only; deeper PDF reads were not possible.

## Search terms used
1. "auxiliary representation learning reinforcement learning generalization distribution shift robot navigation"
2. "PointNet permutation invariant LIDAR encoder navigation policy generalization obstacle density"
3. "contrastive self-supervised auxiliary loss imitation learning out-of-distribution generalization"

## Findings

### Term 1: auxiliary representation learning for RL generalization
- [Cai et al. 2023] "Invariance is Key to Generalization: Representation in Sim-to-Real Transfer for Visual Navigation" — invariant representations are the lever for navigation transfer under distribution shift. URL: https://arxiv.org/pdf/2310.15020
- [Anonymous] "Representation Learning for Out-of-distribution Generalization in RL" — explicitly studies representation choices for OOD RL. URL: https://openreview.net/pdf?id=I8rHTlfITWC
- [Träuble/Dittadi et al. 2021] "The Role of Pretrained Representations for the OOD Generalization of RL Agents" — large empirical study; pretrained/structured representations measurably shift OOD generalization (incl. sim-to-real). URL: https://arxiv.org/pdf/2107.05686
- [Ye et al. 2020] "Auxiliary Tasks Speed Up Learning PointGoal Navigation" — auxiliary self-supervised tasks improve navigation representation + sample efficiency. URL: https://arxiv.org/pdf/2007.04561

### Term 2: PointNet / density-aware LIDAR encoders
- [Park et al. 2023] "Rethinking LiDAR Domain Generalization: Single Source as Multiple Density Domains" — HIGH RELEVANCE: treats one source LiDAR as several density domains and adds a Density Discriminative Feature Embedding (DDFE) module to learn density-invariant features; directly mirrors our train-at-δ=0.04 / eval-across-six-densities setup. URL: https://arxiv.org/pdf/2312.12098
- [Fishman et al. 2022] "Motion Policy Networks" — PointNet++ point-cloud encoder in a navigation/motion policy; hierarchical set abstraction encodes geometry "even with high variation in sampling density." URL: https://arxiv.org/pdf/2210.12209
- [survey] "Deep learning for 3D point cloud processing" — confirms symmetric (max-pool) aggregation = permutation invariance, the structural prior PointNet gives for free. URL: https://arxiv.org/pdf/2509.12452

### Term 3: contrastive self-supervised auxiliary loss for OOD/DG
- [Kim et al. ICCV 2021] "SelfReg: Self-supervised Contrastive Regularization for Domain Generalization" — adds a contrastive regularizer (pull same-class latents together) on top of the task loss; no negative pairs needed, cheap to bolt on. URL: https://arxiv.org/pdf/2104.09841
- [Khosla et al. 2020] "SupCon: Supervised Contrastive Loss" — reported gains in robust generalization and imitation learning vs cross-entropy. URL: https://www.emergentmind.com/topics/supcon-loss
- [DeepMind 2021] "Creating Multimodal Interactive Agents with Imitation and Self-Supervised Learning (MIA)" — BC + auxiliary contrastive loss jointly; template for IL+SSL hybrid. URL: https://arxiv.org/pdf/2112.03763

## Interpretation
There is a clean, distinct-from-offline→online hybrid here: **a paradigm policy
(strongest priors: PIL-Control BC at 78.7 or PPO at 83.0) + an auxiliary
density-invariant LIDAR representation** — either a permutation-invariant
PointNet/set encoder feeding the immutable core MLP, or a contrastive/SSL
regularizer (SelfReg-style) that pulls features from the same scene under
density-perturbation augmentation together. The "single source as multiple
density domains" paper is the most on-point precedent: it manufactures density
domains from one training density, which is exactly what we can do at δ=0.04
without violating the no-curriculum rule (augmentation ≠ changing training
distribution density). Worth one more iteration on the augmentation legality and
on the competing distillation/BC+RL angles before declaring ENOUGH.
