# Websearch Report — Stream `d07`, Batch 1

**Stream**: d07 (hybrid — combination/improvement)
**Batch**: 1
**Total iterations**: 2
**Total WebSearch calls**: 6
**Total WebFetch calls**: 0 (WebFetch unavailable this session — every call was
intercepted and redirected to a context-mode plugin tool that does not exist
(`mcp__...ctx_fetch_and_index` → "No such tool available"); findings are from
WebSearch result snippets/abstracts only)
**Cap hit**: no (stopped at 2 iterations via ENOUGH)

## Search trace

### Turn 1 — representation-learning hybrids (distinct-from-d06, targets density shift)
**Terms chosen** (and why): the angle most directly aimed at OOD high-density
collapse is an auxiliary density-invariant representation feeding the immutable
core MLP.
- auxiliary representation learning RL generalization distribution shift navigation
- PointNet permutation-invariant LIDAR encoder generalization obstacle density
- contrastive self-supervised auxiliary loss imitation learning OOD generalization

**Search resolution** → [see iteration_1.md](iteration_1.md):
- Key finding: "Single Source as Multiple Density Domains" (DDFE) manufactures
  density domains from ONE training density — exact match to our setup. [cite: https://arxiv.org/pdf/2312.12098]
- Key finding: SelfReg contrastive regularizer bolts onto a BC/task loss cheaply
  (no negatives). [cite: https://arxiv.org/pdf/2104.09841]
- Key finding: PointNet++ encodes geometry under high sampling-density variation;
  permutation invariance is free via max-pool. [cite: https://arxiv.org/pdf/2210.12209]

### Turn 2 — distillation/ensemble, BC+RL, density augmentation + legality
**Terms chosen** (and why): scout the two other distinct hybrid families and
confirm the augmentation route is legal under §5 no-curriculum.
- multi-teacher policy distillation ensemble robust generalization RL navigation
- BC-regularized PPO / offline-to-online / RLPD / residual RL navigation
- LIDAR point cloud augmentation density dropout robustness generalization

**Search resolution** → [see iteration_2.md](iteration_2.md):
- Key finding: multi-expert distillation into ONE student via DAgger (+ optional RL
  finetune) is a proven recipe (Parkour-in-the-Wild, MSD, RLDG, MOPD). [cite: https://arxiv.org/abs/2505.11164]
- Key finding: ResFiT residual off-policy RL on a frozen BC base — ~200× faster
  than PPO residual; but offline→online-flavored (d06 collision risk). [cite: https://arxiv.org/pdf/2509.19301]
- Key finding: density-resampling DG augmentation synthesizes multiple effective
  densities from a single source — legal as input augmentation (does NOT change
  env training density). [cite: https://arxiv.org/html/2311.10845v2]

## Citations summary
- [Park et al. 2023] "Rethinking LiDAR Domain Generalization: Single Source as Multiple Density Domains (DDFE)" — https://arxiv.org/pdf/2312.12098 — used in: iteration_1 (term 2)
- [Fishman et al. 2022] "Motion Policy Networks (PointNet++ encoder)" — https://arxiv.org/pdf/2210.12209 — used in: iteration_1 (term 2)
- [survey] "Deep learning for 3D point cloud processing" — https://arxiv.org/pdf/2509.12452 — used in: iteration_1 (term 2)
- [Cai et al. 2023] "Invariance is Key to Generalization (visual navigation sim-to-real)" — https://arxiv.org/pdf/2310.15020 — used in: iteration_1 (term 1)
- [OpenReview] "Representation Learning for OOD Generalization in RL" — https://openreview.net/pdf?id=I8rHTlfITWC — used in: iteration_1 (term 1)
- [Träuble/Dittadi et al. 2021] "Role of Pretrained Representations for OOD Generalization of RL Agents" — https://arxiv.org/pdf/2107.05686 — used in: iteration_1 (term 1)
- [Ye et al. 2020] "Auxiliary Tasks Speed Up Learning PointGoal Navigation" — https://arxiv.org/pdf/2007.04561 — used in: iteration_1 (term 1)
- [Kim et al. ICCV 2021] "SelfReg: Self-supervised Contrastive Regularization for DG" — https://arxiv.org/pdf/2104.09841 — used in: iteration_1 (term 3)
- [Khosla et al. 2020] "SupCon: Supervised Contrastive Loss" — https://www.emergentmind.com/topics/supcon-loss — used in: iteration_1 (term 3)
- [DeepMind 2021] "Multimodal Interactive Agents (MIA): BC + contrastive aux" — https://arxiv.org/pdf/2112.03763 — used in: iteration_1 (term 3)
- [Hutter group 2025] "Parkour in the Wild: Multi-expert Distillation + RL Fine-tuning" — https://arxiv.org/abs/2505.11164 — used in: iteration_2 (term 1)
- [2025] "MSD: Multi-skill distillation" — https://www.researchgate.net/publication/397196955_MSD — used in: iteration_2 (term 1)
- [2025] "RLDG: Robotic Generalist Policy Distillation via RL" — https://www.researchgate.net/publication/395377890_RLDG — used in: iteration_2 (term 1)
- [survey] "Multi-Teacher On-Policy Distillation (MOPD)" — https://www.emergentmind.com/topics/multi-teacher-on-policy-distillation-mopd — used in: iteration_2 (term 1)
- [2025] "ResFiT: Residual Off-Policy RL for Finetuning BC Policies" — https://arxiv.org/pdf/2509.19301 — used in: iteration_2 (term 2)
- [2024] "Residual Learning + Context Encoding for Offline-to-Online RL (RLPD context)" — https://arxiv.org/pdf/2406.08238 — used in: iteration_2 (term 2)
- [Zhao et al. 2022] "Adaptive BC Regularization for Stable Offline-to-Online RL" — https://arxiv.org/abs/2210.13846 — used in: iteration_2 (term 2)
- [Zhang et al. 2023] "Domain Generalization of 3D Object Detection by Density-Resampling" — https://arxiv.org/html/2311.10845v2 — used in: iteration_2 (term 3)
- [Choi et al. 2020] "Part-Aware Data Augmentation (PA-DA) for 3D Detection" — https://arxiv.org/pdf/2007.13373 — used in: iteration_2 (term 3)
- [survey 2023] "Advancements in Point Cloud Data Augmentation" — https://arxiv.org/pdf/2308.12113 — used in: iteration_2 (term 3)

## Dead ends
- Pure social-navigation RL generalization work (crowd dynamics) — off-axis;
  density here is static obstacles, not pedestrian diversity.
- LiDAR registration / object-detection robustness papers — informative on
  density mechanics but task-mismatched (perception, not control policy).

## For the brainstormer
- **Dominant target to beat is the OOD tail**: best paradigm (privileged_rl 85.8)
  still collapses ~99%→~64% from δ=0.04→δ=0.16; the composite up-weights δ=0.12/0.16,
  so only a tail-lift counts. Pick a hybrid mechanism whose theory of action is
  density invariance, not in-distribution polish.
- **Recommended distinct-from-d06 angle #1 (cheapest, most on-point)**: a base
  paradigm (PIL-Control BC, anchor 78.7, or PPO 83.0) + **density-perturbation
  LIDAR augmentation** (density-resampling / beam-dropout / sparsify, per
  arXiv:2311.10845 & 2007.13373) + optional **contrastive consistency loss**
  (SelfReg-style, arXiv:2104.09841) pulling features of the same scene across
  perturbations together. LEGAL under §5: augmentation acts on the observation,
  not the env's fixed δ=0.04 — it is NOT curriculum. Auxiliary encoder/loss sits
  around the immutable (512,256,128) core. "Single source as multiple density
  domains" (arXiv:2312.12098) is the precedent that this exact construction
  generalizes across densities.
- **Recommended distinct angle #2**: **multi-teacher distillation** — fuse
  privileged_rl + pure_rl + pil_control teachers into ONE LIDAR-only student via
  DAgger (Parkour-in-the-Wild recipe, arXiv:2505.11164; optional MOPD adaptive
  teacher weighting). Tests whether ensembling complementary paradigm priors
  raises the OOD ceiling beyond any single paradigm.
- **Treat BC+RL residual / RLPD / BC-regularized-PPO as second-tier for d07**: it
  is offline→online-flavored and therefore the family most likely to collide with
  d06's canonical hybrid. If chosen, differentiate clearly (e.g., residual-on-BC
  ResFiT rather than vanilla offline→online).
- **Architecture note (§12.8)**: a permutation-invariant set/PointNet LIDAR head
  is "density-invariant by construction" and is an auxiliary module (allowed); it
  can be the encoder under any of the above bases.
- **Caveat for any claim**: anchors are single-seed; eval drift is ±0.3 pp only
  with XLA-deterministic flags (else ~±1.4 pp). Any tail-lift below that is noise,
  not signal.
