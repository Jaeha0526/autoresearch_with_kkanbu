# summary_so_far — stream `d11`, batch 1 (tuning-within-constraint)

## What this stream is

`d11` is one of two **tuning-within-constraint** streams (the other is `d10`).
Tuning is defined by **negation** (program.md §5 "Tuning defined by negation",
§12.7): *"No new losses, no new paradigms, no architectural changes. Network
core immutable. Any other hyperparameter is fair."* Batch-1 grinds a **fixed
baseline paradigm assigned upfront** by the brainstormer; later batches re-target
the current champion across all streams. There is **no batch-0 card** for d11 —
the anchor is the targeted paradigm's batch-0 card.

Immutable for every d11 experiment (program.md §5): LIDAR-only perception; frozen
locomotion; core MLP hidden sizes `(512,256,128)`; env `Go1NavigationForestEnvV5`;
training density fixed at δ=0.04 (no curriculum — but optimization-side schedules
LR/warmup/batch/entropy ARE permitted); six-density eval sweep + weighted composite
fixed (weights 1/1/1/1.5/2/2.5, divisor 9.0). Explicitly **allowed** knobs (§5
"What CAN be changed"): hyperparameters (LR, batch size, schedule, warmup),
**normalization**, `action_history_len` k∈{0,1,2,3} (default k=1), reward shaping
(RL only), control-side params (MAF, `lookahead_index`, horizon).

## Chosen distinct angle vs d10

d10's batch_1 websearch directory exists but is **empty** at read time (running in
parallel — cannot read its target). Per the orchestrator's split-guidance, d10 is
expected to grind an **RL paradigm's optimization schedule** (LR/warmup/entropy/
exploration). So d11 takes a **distinct target + distinct knob family**: **tune a
data-driven Behavior-Cloning paradigm (`pil_control`, velocity BC) for
out-of-distribution density generalization**, focusing on the **regularization /
normalization / data-representation** knob family (weight decay, dropout,
observation normalization, batch size, weight averaging EMA/SWA, training-time
input-noise augmentation within the §5 ~same-data-scale rule, action-history k) —
NOT the RL exploration/reward family. If the brainstormer assigns a different
baseline, the field signal on "which BC/offline hyperparameters move the OOD
generalization gap" still applies.

## Current state relevant to this stream

Anchors (`state/anchors/*.json`, WEIGHTED composite per §2; per-density central
tendency = mean per ADR 0003; cross-density = weighted, never plain mean):

| stream | composite (weighted) | δ=0.04 | δ=0.16 | OOD drop 0.04->0.16 |
|---|---|---|---|---|
| privileged_rl | 85.83 (single seed) | 99.0 | 64.0 | -35 pp |
| pure_rl | 83.00 (single seed) | 96.0 | 73.0 | -23 pp |
| **pil_control** | **78.72 (single seed)** | 92.0 | 62.0 | **-30 pp** |
| pil_trajectory | 63.39 (single seed) | 77.0 | 45.0 | -32 pp |
| offline_rl | 62.98 ±~2.7 (seeds 60.4/62.6/65.9) | 92.7 | 35.0 | **-58 pp** |

pil_control / pil_trajectory anchors are from V3-env 66D checkpoints, flagged
provisional-pending V5 re-eval (program.md §12.4/§12.5 notes); treat as the
number-to-beat but not seed-noise-calibrated (single seed -> degenerate CI). Per §2,
no sub-2 pp claim is real signal until the eval-determinism floor (±0.3 pp) is met.

**Dominant failure mechanism (stream topic):** the BC streams' problem is the
**OOD density-generalization gap** — high in-distribution success (δ≤0.04 ~92-99%)
collapsing at δ=0.12-0.16. pil_control loses ~30 pp from δ=0.04->0.16. BC overfits
the δ=0.04 demo distribution; at high density the LIDAR returns are denser/closer
and the policy faces states under-represented in expert data (covariate shift). No
experiment cards exist yet this round (`experiment_cards/{paradigm}/` are empty),
so the failure picture is read from anchor per-density curves, not card parts 6/7.

## Relevant prior websearch reports

None — this is batch 1 and `websearches/d11/batch_0` does not exist (tuning streams
have no batch-0). Sibling batch_1 websearch dirs exist but are empty at read time.

## Known open questions for d11

1. Which BC hyperparameters most improve the **OOD generalization gap** (not just
   in-distribution fit) under a fixed training distribution? (weight decay vs
   dropout vs LR schedule vs batch size vs EMA/SWA weight averaging)
2. Does **observation normalization** (allowed by §5) change density robustness for
   a LIDAR-input BC policy whose input statistics shift with density?
3. Does **action-history length k** (k=1 default; k∈{0..3}) trade smoothness vs OOD
   robustness for BC control?
4. Is there field evidence that BC training-time input-noise / mild augmentation
   (within the ~same-scale §5 rule, no re-collection) closes covariate-shift gaps
   without DAgger (a new data-collection paradigm, out of tuning scope)?
