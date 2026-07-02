# Summary So Far — Brainstormer, Stream `d07`, Batch 2

## 1. This stream-batch's websearch findings
(`websearches/d07/batch_2/report.md`, 3 iterations, 6 WebSearch + 1 WebFetch)
- **A §5-legal fixed-dataset lever EXISTS**: near-obstacle / tail **reweighting** of the velocity-BC loss — **Balanced-BC** (arXiv:2508.06319), **FocalR / continuous focal regression** (BCFL), or **DR-BC** (CDC 2023) / **DrilDICE** (NeurIPS 2024). Up-weights the rare near-obstacle frames that the saturated open-field majority dilutes. No data re-collection, no architecture change. This is the complementary lever d07-B1 part-7 asked for.
- **RECOVER-vs-CREATE is the decisive frame** (fetched arXiv:2508.06319 + arXiv:2206.00695): reweighting can **AMPLIFY** the expert's rare-but-PRESENT clutter-conditioned yaw steering (vyaw_var 0.133 nearest vs 0.084 farthest, ~10% gain on the under-represented behavior in Balanced-BC) but provably **CANNOT manufacture the ABSENT** brake/strafe (vy≡0, vx clutter-invariant) — BC is support-bounded. So d07 may be **structurally anchor-bounded**.
- **§5 boundary**: the strongest driving-IL fixes (BeyondDrive, CF-Driver, KING) **SYNTHESIZE hard negatives / new demos — FORBIDDEN** here. Admissible = reweighting / loss-reshaping over the fixed canonical V5 demos ONLY (SAFE-GIL new demos also forbidden).
- **Implementation caveat** (arXiv:1803.09050 Ren-2018, 1911.01460): B1's plain averaged MSE + **clean-val early-stopping likely UNDER-fit the tail** (minority frames diluted, cut off early). Prefer a tuned/bounded input-conditioned weight or validation-consistent meta-reweighting over **naive monotone focal on a high-capacity encoder** (noise-amplification risk); and ensure best-checkpoint selection rewards tail/near-obstacle fit, not just clean global val.

## 2. Project conventions for this stream (verbatim)
program.md **§12.6** (d06–d09):
> - **d06–d07**: combination / improvement of the paradigm streams. Cross-paradigm hybrids (e.g., offline→online), architectural extensions on top of a paradigm result, or transfer of a paradigm mechanism to another paradigm. The brainstormer designs freely. Because streams run in parallel (§4.2), batch-1 designs from paradigm *priors* (blind to siblings); batches 2–4 fold in whatever sibling results have completed.

program.md **§12.8** (architecture conventions):
> - **Attention** (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather than structural invariance.
> Specifying a non-default LIDAR architecture is an available design decision in any stream's slot proposal (assuming it doesn't violate the core-MLP immutability — auxiliary perception heads around the core are free).

program.md **§12.4** (pil_control base): "Action space: 3D velocity directly (Behavior Cloning on `(75D_obs, 3D_vel)` pairs)"; "core MLP -> 3D output"; demo dataset `data/imitation/forest/v5_clean.hdf5`; "600k steps, batch 1024, learning rate 1e-3, cosine schedule, 1000 warmup"; "default **k=1**".

program.md **§5** legal levers used here: "**Hyperparameters** — learning rate, batch size, schedule, warmup" and "**Network architecture around the core MLP** — attention branches ... auxiliary modules around it are free." Loss-reweighting over the FIXED demos is NOT in the immutable list; demo re-collection/synthesis is forbidden by "**Training data scale**: keep roughly the same order of magnitude of demonstrations (10k-scale, not 10x more)."

## 3. Within-stream prior cards (R5)
- **d07-B1** (`experiment_cards/d07/batch_1/B1.json`, status complete) — PIL-Control velocity BC + density-perturbation LIDAR aug + same-scene L2 consistency loss (lambda=0.5). **Verdict: ROBUSTLY FALSIFIED.** 3-seed composite **73.96 +/- 0.58 = -4.76 pp** below the pil_control anchor 78.72 (tight CI [73.39, 74.56] -> deterministic, not seed noise). OOD tail (delta=0.12/0.16) FELL -6.67 pp. Mechanism (parts 6-7): the consistency loss achieved density-invariance by **DESENSITIZATION** — halved the LIDAR->command Jacobian and damped the **LIDAR->yaw channel MOST (0.45x)**, precisely the A*-expert's SOLE evasive primitive -> 67% straight-in, no-brake, faster-than-baseline collisions (43.7% @ delta=0.16). Part-7 recommends batch-2 = transfer d08-B2's attention head + DROP the consistency loss. No d07 anchor JSON (d07 references pil_control).

## 4. Cross-stream R5 cards relevant to this stream
- **d08-B2** (`experiment_cards/d08/batch_2/B2.json`, status complete) — density-EQUIVARIANT **attention-over-beams LIDAR head** on a pil_control velocity BC vehicle (k=1, h1_clean.hdf5, batch 512). **CONFIRMED** at 3 seeds (round's first 3-seed positive): high-density retention **R = mean(succ@{0.08,0.12,0.16})/succ@0.04 = 0.821** (vs set-pool B1 0.611, +21pp; all seeds clear). Mechanism (parts 6-7): the win is **angular-resolution-preserved, PROXIMITY-SCALED YAW STEERING** off the unpooled 64-beam profile (LIDAR->vyaw Jacobian 4-5x LIDAR->vx; rises 69-292x as obstacles close), NOT speed-caution (**vx pinned ~0.75 in EVERY seed** — same constant-speed expert ceiling). Composite seed-noisy (72.33, CI[59.72,80.89]) from ID base-rate variance (seed_2 goal-branch over-steer -> open-space wander). **Part-7 caveat**: the head improves OOD *retention* but is itself ceiling-bounded by the missing brake/strafe — it can match but not strictly beat the anchor; the dominant OOD failure remains collision at constant speed.

## 5. Reopen candidates in this stream
None. d07-B1 `reopen_candidate: false`.

## 6. What is UNKNOWN (the batch-2 research gap)
d07-B1 part-7 + the websearch isolate one on-stream hybrid: combine d08-B2's CONFIRMED authority-preserving attention head (perception CAPACITY to read near-obstacle geometry) with a §5-legal **near-obstacle reweighting** of the velocity-BC loss (gradient INCENTIVE to FIT the yaw response there). They act on the SAME frames in the SAME direction (unlike B1's consistency loss, which fought the LIDAR signal). Open questions:
1. Does fixed-dataset near-obstacle reweighting (Balanced-BC / DR-BC, input-conditioned, NOT residual focal) **AMPLIFY** the expert's rare-but-present clutter-conditioned yaw steering enough to convert d07-B1's 67%-straight-in collisions into evasions, **reducing the delta=0.12/0.16 tail collision rate** vs both d07-B1 AND the plain pil_control anchor tail?
2. Does the attention head's capacity COMPOUND with the reweighting incentive, or does down-weighting open-field frames AMPLIFY d08-B2's seed-2 open-space-wander ID variance?
3. **The honest ceiling**: can any §5-legal lever move the *absolute* composite above 78.72, or is d07 **structurally anchor-bounded** by the BC yaw-only support limit — in which case the deliverable is the mechanism decomposition (perception-capacity vs yaw-fit-incentive vs the ABSENT evasive primitive), not a composite beat?
