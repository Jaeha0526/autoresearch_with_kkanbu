# Summary so far — Stream `offline_rl`, Batch 2

## Current state relevant to this stream

The `offline_rl` paradigm anchor is the batch-0 IQL recipe, re-anchored
2026-06-27 in `state/anchors/offline_rl.json`. The benchmark is the **weighted
composite** (program.md §2; weighted across the six densities, never a plain
mean; each density's central tendency is the mean per ADR 0003):

- **composite_weighted = 62.98**, 95% CI **[60.44, 65.94]**, 3 seeds (1/7/42),
  `obs_dim=75`, k=0, `provisional=false`.
- Per-density success (mean): 0.01->98.7 | 0.02->97.7 | 0.04->92.7 | 0.08->67.3 |
  0.12->44.7 | 0.16->35.0. Weight concentrates on the OOD tail (2.0/2.5 @
  0.12/0.16), so any modification's marginal value is dominated by cluttered-scene
  behavior.
- Any claim landing inside [60.44, 65.94] is within seed noise and is **not** a
  meaningful improvement; a real win must clear the CI upper, 65.94.

**Batch-1 result to build on** (`experiment_cards/offline_rl/batch_1/B1.json`,
status `complete`). The single B1 axis was the §12.3/§12.8 core-MLP capacity port
(IQL actor trunk [256,256]->(512,256,128), attention demoted to auxiliary), all
other B0 hyperparams frozen. Outcome: **3-seed WITHIN-NOISE NULL** -- composite
61.46 +/- 3.81 vs anchor 62.98; tail mean (0.12,0.16) 39.50 vs 39.84 (washed out).
The favorable seed-1 reading (66.44) did not replicate.

**Dominant failure mechanism (B1 parts 6/7).** The mechanism analysis concluded
actor width is **not** IQL's binding constraint -- the **critic is corrupt**:
- Q-value inflation is severe and universal: `q_mean` trajectories peak
  **281 / 248 / 488** against a sparse **+10** reward -- gross Bellman
  overestimation in every seed.
- Q sign-flips across steps; `q_mean` at the selected best-step is non-monotone
  (s1 129, s2 **-103** negative, s3 134) -- the value signal is too noisy to pick
  a comparable checkpoint.
- The d=0.16 tail failure is **TIMEOUT-dominated** and behaviorally specific:
  on the timeout subset, path-stretch (path len / straight-line distance) is
  **< 1** (0.59/0.78/0.90 -- locally trapped, covers *less* net ground than a
  beeline, not globally circuitous), and the heading-vs-bearing residual is a
  flat **~1.5 rad / ~86 deg** across all checkpoints (the robot commands speed
  roughly perpendicular to the goal -- persistent steady mis-heading, **not**
  oscillation/indecision; heading jitter actually decreases with step).
- Confound flagged: the 3 seeds early-stopped at **different** best-steps
  (50k/80k/100k) under the unstable IQL/AWR val signal, and the earlier-step seed
  scored highest on the tail (best_step <-> 0.16-tail corr -0.99, n=3). Checkpoint
  timing is a first-order contaminant on the tail; B2 must kill it.

**kkanbu's implied B2 direction (B1 part 7).** Attack the critic single-axis:
first **pin a comparable fixed eval step across seeds** (or a value-independent
selection rule) to kill the checkpoint-timing confound, THEN sweep **ONE**
Q-inflation knob -- the IQL expectile tau, or a stronger **value-regularization /
reward-scale normalization** against the +10 sparse signal -- holding actor and
everything else frozen at B0. Falsifier: the d=0.16 tail must rise meaningfully
**AND** the trapping signature (sub-1 path-stretch + ~86 deg mis-heading) must
shrink; a tail lift without the mechanism moving is just another confound.

## Relevant prior websearch (batch_1, `websearches/offline_rl/batch_1/report.md`)

Batch-1 search surfaced the **conservatism / data-reweighting** axis (kkanbu held
architecture fixed):
- **Milder conservatism** generalizes better beyond support -- MCQ (Lyu et al.
  2022) 72.8 vs IQL 59.9 on non-expert data; strict CQL conservatism restricts
  OOD generalization (CQL-ReDS / DiSA-IQL).
- **Trajectory/return reweighting** of mixed datasets (Yue et al.,
  harness-offline-rl) recovers improvement under-exploited on mostly-low-return
  data -- algorithm-agnostic, drop-in.
- **Cal-QL** (Nakamoto et al. 2023) calibrates CQL Q-values but **requires an
  online phase** -> set aside (breaks the fixed-distribution offline control).

These framed B1 around the policy/data side. B2's mechanism finding sharpens the
target to the **critic's value calibration itself** -- the un-searched lever.

## Known open questions (for B2)

1. What concrete, single-axis knobs most reliably tame **sparse-reward Q-value
   over-inflation** in IQL specifically (expectile tau, value-reg, reward
   scaling/normalization) -- and which move the OOD tail vs only the in-support
   mean?
2. Is the d=0.16 tail failure a property of the **learned critic** or of the
   recipe that produces it? What does the literature say about IQL critic
   divergence under sparse goals + distribution shift?
3. How to do **value-independent / fixed-step checkpoint selection** for unstable
   offline-RL value functions (early-stopping instability) -- to kill the timing
   confound before a clean tau/value-reg sweep.
4. Whether **goal-misheading / local-minima** in offline-RL navigation has a
   named literature signature pointing at the value function rather than the
   policy.
