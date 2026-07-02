# Websearch Report — Stream `d06` (hybrid), Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 2 | **WebSearch calls**: 6 | **Cap hit**: no
d06 has NO batch-0 card and NO anchor JSON (hybrid stream, designs from paradigm priors, blind to siblings).

## Cross-stream framing
Sibling anchors (single-seed, weighted composite): privileged_rl 85.83, pure_rl 83.0, pil_control 78.72, pil_trajectory 63.39, offline_rl 62.98 [60.4,65.9]. Dominant cross-stream failure: all paradigms hold ID (δ≤0.04, 92-99%), collapse OOD δ=0.12-0.16 (62-73%). OOD ceiling looks like a task-formulation property across loss surfaces (§13.5) — break it by changing formulation. Immutables: LIDAR-only, frozen loco, V5, train δ=0.04, no curriculum, ~10k demos, core MLP (512,256,128) fixed (aux modules free).

## For the brainstormer
- Target = the shared OOD collapse; literature treats this as density-domain-generalization (DDFE / single-source-as-multiple-density-domains, 2312.12098) — closest external analog to R5's sweep.
- **Hybrid recipe A — offline→online**: offline-pretrain (IQL/CQL on v5_clean.hdf5, 62.98 anchor) then online RL fine-tune. Stabilizers: RLPD symmetric 50/50 online/offline sampling + LayerNorm critic; annealed BC-regularization weight. Attacks the offline-data ceiling (§12.3). NOTE: online RL here is off-policy (SAC) vs repo's PPO — scope trainer wire-up cost. Higher ceiling, higher infra risk.
- **Hybrid recipe B — strongest-anchor + aux/architecture**: build on privileged_rl (85.83) with a density-invariant perception aux module (PointNet set-encoder / circular CNN) around the immutable core (legal per §12.8), and/or an aux occupancy/collision-risk prediction head (SCOPE). Permutation-invariant set encoders are density-invariant by construction — mechanistic OOD bet. Lower infra risk.
- Cheap orthogonal knob: LIDAR input dropout/jitter (legal under §5, perturbs perception not the fixed obstacle field); pair with collision penalty (cited safety caveat: noise can raise risk-taking).
- Recommend recipe B as lower-infra-risk single-batch test; recipe A higher-ceiling/more-novel.

## Citations
- Offline→online RL social nav — https://arxiv.org/abs/2510.00466
- Balanced replay + pessimistic Q-ensemble — https://arxiv.org/pdf/2107.00591
- PTGOOD (plan to go OOD) — https://arxiv.org/abs/2310.05723
- DDFE single-source-multi-density — https://arxiv.org/pdf/2312.12098
- RLPD — https://arxiv.org/pdf/2302.02948
- Adaptive BC Regularization offline→online — https://ar5iv.labs.arxiv.org/html/2210.13846
- SCOPE occupancy prediction — https://arxiv.org/pdf/2407.00144
- Distillation-PPO — https://arxiv.org/html/2503.08299
- Auxiliary Tasks for Point-Goal Nav (WACV21) — https://openaccess.thecvf.com/content/WACV2021/papers/Desai_Auxiliary_Tasks_for_Efficient_Learning_of_Point-Goal_Navigation_WACV_2021_paper.pdf
