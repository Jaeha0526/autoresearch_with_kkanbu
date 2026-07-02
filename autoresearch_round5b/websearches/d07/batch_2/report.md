# Websearch Report — Stream `d07`, Batch 2

**Stream**: d07 (hybrid — combination/improvement; `anchor_reference=['pil_control']`, anchor 78.72)
**Batch**: 2
**Total iterations**: 3
**Total WebSearch calls**: 6
**Total WebFetch calls**: 1 (arXiv:2508.06319; other fetches deferred — snippet/abstract evidence sufficed)
**Cap hit**: no (stopped at 3 iterations via ENOUGH)

## Search trace

### Turn 1 — fixed-dataset reweighting + the hard support limit
**Terms chosen** (and why): The card-pinned d08-attention-head hybrid is ceiling-
bounded; the live question is whether a §5-legal fixed-dataset reweighting lever can
attack the BC collision-geometry ceiling, and the provable limit of doing so.
- behavioral cloning sample reweighting critical states imbalanced demonstrations rare safety-critical frames
- behavioral cloning cannot extrapolate beyond demonstration support out-of-support actions offline RL stitching limitation
- (3rd term deferred to iter 2)

**Search resolution** → [see iteration_1.md](iteration_1.md):
- Key finding: **Balanced-BC** (Sagar et al. 2025) is a near-exact match — proves
  equal-weighting yields majority-mimicking policies (goal-reaching over obstacle-
  avoidance), reweights toward the minority behavior, ~10% success boost; and the
  fetched PDF states the hard limit: reweighting RECOVERS rare-but-present behaviors
  but CANNOT create absent ones — "bounded by the demonstrated behavior repertoire."
  [cite: https://arxiv.org/abs/2508.06319]
- Key finding: BC is support-bounded; explicit BC keeps the policy in-support, and BC
  regularization imposes a ceiling when dataset actions are suboptimal/incomplete.
  [cite: https://arxiv.org/abs/2206.00695]

### Turn 2 — §5-legal loss-reshaping implementation + driving-IL precedent
**Terms chosen** (and why): d07's student is a continuous velocity regressor, so the
reweighting must be a continuous-target loss; and check the driving-IL community's
near-collision-frame emphasis and which variants are §5-legal vs forbidden.
- focal loss regression hard example mining imbalanced continuous targets long-tail regression reweighting
- end-to-end driving imitation learning upweight near-collision near-obstacle frames safety-critical sampling representation

**Search resolution** → [see iteration_2.md](iteration_2.md):
- Key finding: **FocalR / Balanced Continuous Focal Loss (BCFL)** reshape a regression
  loss to focus gradient on hard/rare samples — a fixed-dataset (no data touch) route
  that up-weights the near-obstacle frames where the expert's yaw primitive fires.
  [cite: https://www.emergentmind.com/topics/focal-regression-focalr]
- Key finding: driving-IL confirms the diagnosis (symmetric MSE is blind to risk
  asymmetry = d07's straight-in collision mode) AND a §5 boundary — high-performing
  fixes that SYNTHESIZE hard negatives (BeyondDrive, CF-Driver) are FORBIDDEN; only
  reweighting/asymmetric-loss over the fixed demos is admissible.
  [cite: https://arxiv.org/html/2605.19771v1 ; https://arxiv.org/pdf/2509.17940]

### Turn 3 — DR-BC + encoder×reweighting interaction
**Terms chosen** (and why): confirm the task-named DR-BC is a real algorithm; resolve
sub-question 3 (does reweighting compound or conflict with a high-capacity attention
encoder; known failure modes).
- distributionally robust imitation learning DRO reweighting tail risk behavioral cloning
- sample reweighting interaction representation learning capacity attention encoder rare examples helps or hurts feature learning

**Search resolution** → [see iteration_3.md](iteration_3.md):
- Key finding: **DR-BC** (Ghavamzadeh et al., CDC 2023) and **DrilDICE** (KAIST,
  NeurIPS 2024) are named distributionally-robust BC algorithms that optimize per-
  sample weights to up-weight the high-loss tail — principled, §5-legal, no online
  interaction. [cite: https://mohammadghavamzadeh.github.io/PUBLICATIONS/cdc23.pdf ; https://ailab.kaist.ac.kr/papers/pdfs/2024DrilDICE.pdf]
- Key finding: rare/minority frames are diluted by averaged gradients and "early
  stopping may trigger before rare examples are truly optimized" — explains why B1's
  plain MSE + clean-val early-stopping under-served the tail; Ren-2018 validation-
  consistent meta-reweighting is the safer instantiation vs naive focal weighting on
  a high-capacity encoder. [cite: https://arxiv.org/pdf/1803.09050]

## Citations summary
- [Sagar et al. 2025] "Towards Balanced Behavior Cloning from Imbalanced Datasets" — https://arxiv.org/abs/2508.06319 (pdf https://arxiv.org/pdf/2508.06319 ; Springer https://link.springer.com/article/10.1007/s10514-025-10237-0) — iter 1
- [emergentmind] "Filtered Behavior Cloning" — https://www.emergentmind.com/topics/filtered-behavior-cloning — iter 1
- [Goo & Niekum 2022] "Know Your Boundaries: The Necessity of Explicit BC in Offline RL" — https://arxiv.org/abs/2206.00695 (pdf https://arxiv.org/pdf/2206.00695) — iter 1
- [FocalR / BCFL] "Focal Regression (FocalR)" — https://www.emergentmind.com/topics/focal-regression-focalr — iter 2
- [survey 2023] "A survey and taxonomy of loss functions in ML" — https://arxiv.org/pdf/2301.05579 — iter 2
- [BeyondDrive 2026] "Beyond Imitation: Learning Safe End-to-End Autonomous Driving from Hard Negatives" — https://arxiv.org/html/2605.19771v1 — iter 2
- [DriveDPO 2025] "DriveDPO: Policy Learning via Safety DPO" — https://arxiv.org/pdf/2509.17940 — iter 2
- [2024] "Good Data Is All Imitation Learning Needs" — https://arxiv.org/html/2409.17605v1 — iter 2
- [Bhardwaj/Xie/Boots/Ghavamzadeh CDC 2023] "Distributionally Robust Behavioral Cloning (DR-BC)" — https://mohammadghavamzadeh.github.io/PUBLICATIONS/cdc23.pdf (IEEE https://ieeexplore.ieee.org/document/10383976/) — iter 3
- [KAIST AILab NeurIPS 2024] "DrilDICE: Mitigating Covariate Shift in BC via Robust Stationary Distribution Correction" — https://ailab.kaist.ac.kr/papers/pdfs/2024DrilDICE.pdf — iter 3
- [2021] "Distributional Robustness Loss for Long-tail Learning" — https://arxiv.org/pdf/2104.03066 — iter 3
- [Ren et al. ICML 2018] "Learning to Reweight Examples for Robust Deep Learning" — https://arxiv.org/pdf/1803.09050 — iter 3
- [2019] "A Failure of Aspect Sentiment Classifiers and an Adaptive Re-weighting Solution" (reweighting dynamics / rare-example under-optimization) — https://arxiv.org/pdf/1911.01460 — iter 3

## Dead ends
- BeyondDrive / CF-Driver / KING hard-negative & counterfactual SYNTHESIS — high-
  performing but FORBIDDEN under d07 §5 (they generate new/failed trajectories; d07
  may not re-collect or synthesize demos). Useful only as the diagnosis, not the fix.
- Pure offline→online / RLPD residual routes (carried from batch-1 dead-ends) remain
  d06-collision-prone and out of d07's BC scope; not pursued this batch.

## For the brainstormer
- **Confirmed §5-legal lever exists**: fixed-dataset **near-obstacle / tail
  reweighting** of the velocity-BC loss — Balanced-BC (arXiv:2508.06319), FocalR/BCFL
  continuous-focal regression, or **DR-BC** (CDC 2023) / DrilDICE (NeurIPS 2024) —
  up-weights the rare near-obstacle frames the saturated-open-field majority dilutes.
  No data re-collection, no architecture change; pairs cleanly with the d08 attention
  head. This is the COMPLEMENTARY lever the card part-7 asked for.
- **Recover-vs-create is the decisive frame**: reweighting can AMPLIFY the expert's
  rare-but-PRESENT clutter-conditioned yaw steering (vyaw_var 0.133 nearest vs 0.084
  farthest), worth ~10% on the under-represented behavior in the Balanced-BC result.
  It provably CANNOT manufacture the ABSENT brake/strafe (vy==0, vx clutter-invariant)
  — BC is support-bounded (arXiv:2206.00695; Balanced-BC PDF).
- **Honest ceiling answer**: the ONLY §5-legal path strictly above the 78.72 anchor is
  if amplified yaw-avoidance alone converts straight-in collisions into evasions and
  closes the −6.67pp tail. If the recoverable yaw channel is insufficient, d07 is
  **structurally anchor-bounded** under §5 — flag this explicitly in the slot's
  expected_falsification (frame the win as OOD-tail/collision-rate reduction, not a
  guaranteed composite beat).
- **Encoder × reweighting is plausibly COMPLEMENTARY**: the d08 attention head gives
  the angular-resolution CAPACITY to read near-obstacle geometry; reweighting gives
  the gradient INCENTIVE to fit the yaw response there. They act on the same frames in
  the same direction (unlike B1's consistency loss, which fought the LIDAR signal).
- **Implementation caveat from reweighting dynamics**: B1's plain averaged MSE +
  clean-val early-stopping likely UNDER-fit the tail (minority frames diluted, cut off
  early; arXiv:1803.09050, 1911.01460). Prefer validation-consistent meta-reweighting
  (Ren 2018) or a tuned focal/DR weight over naive monotone focal on a high-capacity
  encoder (noise-amplification risk); and ensure best-checkpoint selection rewards
  tail/near-obstacle fit, not just clean global val loss.
- **§5 boundary to respect**: the strongest driving-IL fixes (BeyondDrive, CF-Driver)
  SYNTHESIZE hard negatives — FORBIDDEN here. Keep the lever to reweighting / loss-
  reshaping over the fixed canonical V5 demos only.
