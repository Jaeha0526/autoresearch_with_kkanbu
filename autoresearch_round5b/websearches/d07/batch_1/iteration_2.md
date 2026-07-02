# Iteration 2 — Stream `d07`, Batch 1

## Search rationale
Iteration 1 established the representation-learning angle. To give the
brainstormer a clear distinct-from-d06 choice, I scouted the two other leading
distinct hybrid families and the augmentation legality question: (1) multi-teacher
policy distillation / ensemble into one LIDAR student (combine the strong paradigm
anchors); (2) BC+RL hybrids — residual RL on a frozen BC base, RLPD, BC-regularized
PPO (note: offline→online-flavored, likely overlaps d06); (3) density-aware LIDAR
point-cloud augmentation for cross-density robustness, checking it stays legal
under the §5 no-curriculum / fixed-training-density rule.

WebFetch remained unavailable (same plugin-intercept failure as iteration 1);
findings are from WebSearch snippets/abstracts.

## Search terms used
1. "multi-teacher policy distillation ensemble robust generalization reinforcement learning robot navigation"
2. "behavior cloning regularized PPO offline to online hybrid RLPD residual reinforcement learning navigation"
3. "LIDAR point cloud data augmentation density dropout robustness obstacle avoidance generalization"

## Findings

### Term 1: multi-teacher distillation / ensemble
- [ETH/Hutter group 2025] "Parkour in the Wild: General Agile Locomotion via Multi-expert Distillation and RL Fine-tuning" — train terrain-specific experts, distill into ONE foundation policy via DAgger, then RL-finetune; recipe for fusing several specialists into a unified robust student. URL: https://arxiv.org/abs/2505.11164
- [2025] "MSD: Learning general and agile locomotion using multi-skill distillation" — multiple skill teachers → single general student. URL: https://www.researchgate.net/publication/397196955_MSD_Learning_general_and_agile_locomotion_using_multi-skill_distillation
- [2025] "RLDG: Robotic Generalist Policy Distillation via Reinforcement Learning" — RL-quality teachers distilled into a generalist; adaptive teacher weighting. URL: https://www.researchgate.net/publication/395377890_RLDG
- [survey] "Multi-Teacher On-Policy Distillation (MOPD)" — RL-based adaptive per-teacher weighting over vanilla multi-teacher KD. URL: https://www.emergentmind.com/topics/multi-teacher-on-policy-distillation-mopd

### Term 2: BC+RL hybrids (flag: overlaps d06's offline→online)
- [2025] "ResFiT: Residual Off-Policy RL for Finetuning Behavior Cloning Policies" — treat frozen BC policy as black-box base, learn lightweight per-step residual via off-policy RL; reports ~200× faster convergence than on-policy PPO residual + near-perfect success. URL: https://arxiv.org/pdf/2509.19301 (project: https://residual-offpolicy-rl.github.io/)
- [Ball et al. 2023] "RLPD" — mix offline demos + online data in every batch, layer-norm to curb value overestimation; strong sample-efficient offline+online. URL: https://arxiv.org/pdf/2406.08238 (referenced therein)
- [Zhao et al. 2022] "Adaptive Behavior Cloning Regularization for Stable Offline-to-Online RL" — adapt the BC-regularization weight to avoid early collapse on the offline→online switch. URL: https://arxiv.org/abs/2210.13846

### Term 3: density-aware LIDAR augmentation
- [Zhang et al. 2023] "Domain Generalization of 3D Object Detection by Density-Resampling" — HIGH RELEVANCE: resample a single-density source point cloud to synthesize multiple effective densities as a DG augmentation; directly transferable to our single-training-density LIDAR. URL: https://arxiv.org/html/2311.10845v2
- [Choi et al. 2020] "Part-Aware Data Augmentation (PA-DA) for 3D Object Detection" — dropout / sparse (FPS-retain-30%) / jitter / swap / mix augmentations build robustness to point dropout & low resolution. URL: https://arxiv.org/pdf/2007.13373
- [survey 2023] "Advancements in Point Cloud Data Augmentation for Deep Learning" — taxonomy of density/dropout/noise augmentations. URL: https://arxiv.org/pdf/2308.12113

## Interpretation
Three distinct hybrid families now have concrete precedent. **Legality note** that
matters for the brainstormer: density-resampling / dropout LIDAR augmentation
operates on the *observation* fed to the student, NOT on the env's obstacle
generation — so it does NOT change the fixed training density (δ=0.04) and is
legal under §5 (no curriculum). That makes "base paradigm + density-perturbation
augmentation + (optional) contrastive consistency loss across the perturbations"
a clean, cheap, distinct-from-d06 slot that targets exactly the δ=0.12/0.16 tail.
Multi-teacher distillation (fuse privileged_rl + pure_rl + pil_control into one
LIDAR student) is the other strong distinct candidate. BC+RL residual/RLPD is
powerful but offline→online-flavored, so it is the family most likely to collide
with d06 — recommend the brainstormer treat it as second-choice for d07.

## ENOUGH
Reason: three concrete, distinct-from-d06 hybrid families now have actionable
precedent + a verified §5-legality argument for the augmentation route, which is
sufficient for the brainstormer to propose one d07 batch-1 slot. Stopping at
2 iterations.
