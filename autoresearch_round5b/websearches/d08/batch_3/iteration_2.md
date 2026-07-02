# Iteration 2 — Stream `d08`, Batch 3

## Search rationale
Iteration 1 established the necessity-ablation case at the theory level (attention
not specifically necessary; circular padding is the minimal ring-equivariant CNN
design). This turn gets (a) a concrete, deployed 1D-CNN-for-LiDAR-control template
to ground the circular-CNN candidate encoder, and (b) literature for the SECONDARY
lever from B2 part-7 gap-(2): the ID seed-variance is a goal→yaw gain operating
point that is invisible to val-loss (open-space wander/timeout) — so I probe
closed-loop checkpoint selection (val-loss↔closed-loop mismatch) and cheap
covariate-shift / compounding-error mitigations (noise injection) that target the
wander failure on the existing demo set without re-collection (§5 / no
re-collection constraint).

## Search terms used
1. "behavior cloning validation loss does not predict closed-loop performance checkpoint selection"
2. "1D convolutional neural network lidar reactive navigation obstacle avoidance steering"
3. "imitation learning compounding error covariate shift policy curvature heading drift"

## Findings

### Term 1: "behavior cloning validation loss does not predict closed-loop performance"
- [Search aggregate; abc.bot "Scalable Behavior Cloning" / RB2 arXiv 2203.08098] Across 16 checkpoints, real-world closed-loop success correlates strongly with TRAINING loss and VALIDATION ACTION ERROR, but is essentially UNCORRELATED with validation loss. URL: https://abc.bot/ ; https://arxiv.org/pdf/2203.08098
- [neo-x 2026] "Behavioral Cloning Breaks in Predictable Ways" — one-step prediction quality does NOT guarantee long-horizon (closed-loop) stability; BC looks strong under teacher-forced metrics while failing closed-loop; failures are SYSTEMATIC: compounding drift (DAgger O(T²ε) bound), mode-averaging, and sensitivity to initialization/seed. URL: https://neo-x.github.io/blog/2026/02/21/behaviour-cloning-blog-post.html
- Direct support for B2 gap-(2): val-loss is the wrong selection criterion; select on a closed-loop ID rollout metric (or validation action error), not best val-loss. "Sensitivity to initialization" = the ~20pp ID seed-variance B2 observed.

### Term 2: "1D CNN lidar reactive navigation obstacle avoidance steering"
- [Concrete template, search aggregate] A common, deployed reactive-nav design = two 1D-CNN layers over LiDAR range scans → fully-connected MLP → low-level steering commands (left/right/straight); real-time on differential-drive robots. Grounds the circular-CNN candidate's sizing (small kernel, 1–2 conv layers before the immutable core). URL: https://arxiv.org/html/2509.08095v1 (CNN sensor-fusion obstacle avoidance) ; https://arxiv.org/pdf/2102.08758
- [arXiv 2310.19670] (re-cited) attention-nav ablation attributes gains to selective attention on collision-relevant SUBSECTORS — i.e., local angular neighborhoods, which a circular CNN's receptive field captures structurally. URL: https://arxiv.org/html/2310.19670v2
- Interpretation: 1D conv over the beam ring is a field-standard, real-time encoder for exactly this LiDAR→steering mapping — low implementation risk for the ablation arm; the only project-specific tweak is CIRCULAR padding (beam 63↔0) per §12.8.

### Term 3: "imitation learning compounding error covariate shift heading drift"
- [Laskey 2017] DART — inject Gaussian noise into the demonstrator's actions at collection time to widen state coverage and make BC robust to compounding error; a non-interactive (no online expert) alternative to DAgger. URL: http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf
- [Spencer 2021] "Feedback in Imitation Learning: The Three Regimes of Covariate Shift" — characterizes WHEN BC compounding error is benign vs catastrophic, tied to feedback/recoverability; a lens for why goal-gain over-steer → unrecoverable open-space wander. URL: https://arxiv.org/pdf/2102.02872
- Caveat for §5: DART needs action-noise at COLLECTION time → would require re-collection (disallowed for d08 demos). Noise can instead be added as INPUT/observation augmentation on the existing demos at train time (LiCS σ=0.25, batch-2 finding), which is §5-clean.

## ENOUGH — reason
Both batch-3 questions are now field-grounded: (primary) the necessity ablation is
supported — attention is interchangeable with conv and a structure-preserving
non-attention encoder (circular CNN / per-beam mixer) should recover B2's
per-beam-structure mechanism; (secondary) closed-loop / validation-action-error
checkpoint selection is the field-standard fix for the val-loss-invisible ID
seed-variance. The brainstormer has enough to specify the encoder tiers and the
selection lever; further searches would be redundant.
