# Summary So Far — Brainstormer, Stream `pure_rl`, Batch 2

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/pure_rl/batch_2/report.md` (kkanbu closed the loop at iteration 2, "ENOUGH").

- **Closing-velocity-direction GATE, not a distance gate.** The load-bearing transfer is the Collision-Cone CBF (C3BF, arXiv 2309.01898): build the safety signal on the *relative/closing velocity* and fire it ONLY when the approach vector points "into the cone" (toward an obstacle). This targets B1's measured delta0.16 mechanism (positive vx carried into point-blank contact) that a distance-gated brake under-reacts to.
- **The gate IS the over-braking guard, by construction.** C3BF gives zero intervention when the margin holds (u*=0), so a closing-speed-direction gate does not fire at low density / open field — structurally protecting the delta0.01-0.08 bands the two-sided falsifier watches.
- **Cap commanded decel to an absorbable budget; carry a fall-rate guard.** The limited-actuation CBF (arXiv 2401.05629) bounds control to the admissible set up front (a single gamma tunes conservatism); this is the direct countermeasure to the sibling d10-B2 failure (blunt closing-speed penalty converted collisions into FALLS because the frozen loco controller couldn't absorb the commanded decel).
- **TTC/closing-speed beats distance as the risk signal** (Tfresh, AAMAS 2023; EB-CADRL negative control, arXiv 2408.14183) — but the field gives a FORM (inverse-TTC, cone-gated), NOT a transferable coefficient; pilot the single scalar with a small sweep.

## 2. Project conventions for this stream
Verbatim from program.md §12.1 (`pure_rl` / PPO) and §5:

- §12.1 reward weighting (from `pure_rl/training_config.py`): "`collision = -10` ... `fall = -50`, `goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`, `boundary = -0.5`" and "`velocity_smoothness = -1`: kkanbu-tunable knob (streams 1-2 and 10-11)".
- §12.1: "Critic: symmetric (sees same obs as actor — no privileged info)"; "Training steps: ~15M"; "Action-history length: kkanbu-available knob `action_history_len in {0,1,2,3}` ... R5 default **k=1**".
- §5 (CAN change, RL only): "**Reward structure (RL only)** — shaping terms, collision weighting, curricula. `velocity_smoothness_scale` is a kkanbu-available knob."
- §5 (immutable): "**Training distribution is fixed throughout training (no curriculum learning).** ... Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."
- §5 (immutable): "**Network hidden sizes for the core policy MLP**: `(512, 256, 128)`. Non-negotiable. Auxiliary modules around the core MLP may have their own dimensionalities."

## 3. Within-stream prior cards (R5)
Own-stream anchor (`state/anchors/pure_rl.json`): **pure_rl-B0 = 82.999 WEIGHTED** (single-seed, non-provisional; per-density 100/100/96/87/69/73; weights 1/1/1/1.5/2/2.5, divisor 9). NOTE: this is the canonical anchor; an "87.5" figure in some build notes is the *unweighted* mean and is NOT the comparison bar.

- **pure_rl-B1** (`experiment_cards/pure_rl/batch_1/B1.json`, category `entropy-regularization`, status **complete**, 3-seed): single-axis `entropy_cost` 0.000172->0.001. Result: composite **83.44 ± 1.47** (CI [81.83, 84.78]); anchor 83.0 inside CI -> **FLAT, FALSIFIED** at the +2 bar. Mechanism (3-turn kkanbu-directed): the entropy bump shifted the trained **deterministic mean** braking law to RELEASE the close-range brake over the final <1 m (vx-std flat ~1.4, lag-1 autocorr ~0.999 everywhere -> noise-leak REFUTED). Asymmetric coverage-window-shift: delta0.12 **+10pp** (CI excludes anchor) traded against delta0.16 **-6pp** giveback; because delta0.16 carries weight 2.5 vs delta0.12's 2.0, the net composite is flat. Event-level: delta0.16 collisions carry **positive mean vx (+0.094)** — driving forward at minimum clearance (the late-release smoking gun); delta0.16 successes carry -0.302. Timeout = 0% at every density (decisive policy, charges through). **part 7 (kkanbu) opens exactly one lever**: a single-coefficient soft **inverse-TTC reward penalty** (closing-speed gated on short LiDAR range), restore-continuation from the same ckpt, with a **two-sided falsifier** (delta0.16 >= +4pp WITHOUT delta0.12 giveback AND no delta0.01-0.08 regression).

## 4. Cross-stream R5 cards relevant to this stream
**d10-B2** (`experiment_cards/d10/batch_2/B2.json`) — directly informs this slot; its part 7 designs the exact next step:
- d10-B2 added ONE PPO reward term `-k * closing_speed * 1[min_beam_range < d_gate]` on the **same pure_rl-B0 014959 restore recipe**, swept scalar k (gate fixed). 3-seed (k=0.5): composite **84.30 ± 0.42** vs d10-B1 84.80 -> **essentially identical, did not improve**. delta0.16 = 68.0 (-2.0 vs B1), delta0.12 = 81.3 (+1.3).
- **Mechanism (the load-bearing finding for this batch)**: the blunt global closing-speed penalty is **untargeted** — it rescues true-conflict layouts but ruins winnable ones into **braking tip-over FALLS** (delta0.16 fall 5.7% mean), because "the hard decel exceeds what the frozen loco controller can absorb." Failure-set overlap only 0.12 -> ~68-70 is a **rescue/ruin balance point**, not a fixed ceiling. k=0->0.5 rescues 18 / introduces 9 / net flat.
- **d10-B2 part 7 (verbatim, the design directive)**: "It's to GATE the penalty on the conflict signal itself (rate-of-range-closure / inverse-TTC) rather than on raw closing-speed-at-short-range, AND to cap the commanded deceleration to the loco-controller's measured absorbable budget so the rescue can't tip into a fall. Hold the gate form fixed, sweep the one new selectivity scalar, same restore recipe. The two-sided falsifier stays ... but now I'd add the explicit fall-rate guard, since this experiment taught me the giveback hides in falls, not collisions."

## 5. Reopen candidates in this stream
None. pure_rl-B1 has `reopen_candidate: false`; no prior batch-2 cards exist for this stream.

## 6. What is UNKNOWN
B1 closed entropy-as-density-invariance and isolated the mechanism to a single short-range braking-commitment lever; d10-B2 proved the **blunt** form of attacking it fails. The open questions kkanbu's proposal must address:

1. **Can the braking commitment be made monotone in closing-speed-at-range WITHOUT giving back the delta0.12 gain** — a genuine density-invariant lift, not another window-slide along the same Pareto?
2. **Selectivity**: does gating on the *conflict signal* (rate-of-range-closure / inverse-TTC, closing-velocity-direction) rather than raw closing-speed-at-short-range convert the delta0.16 charge-throughs (positive-vx late-release) to successes while leaving winnable layouts untouched?
3. **Decel-budget feasibility**: what cap keeps the commanded deceleration inside the frozen loco controller's absorbable budget so rescues don't convert into tip-over falls (the d10-B2 failure)? This is the new ingredient B1/d10-B2 did not have.
4. **Falsifier completeness**: B1/d10-B2 both taught that "the giveback hides in falls, not collisions" — so the two-sided clause (delta0.16 >= +4pp, no delta0.12 giveback, no delta0.01-0.08 regression) now needs an **explicit fall-rate guard**. What is the precise guard?
5. Single-coefficient attribution discipline: the field gives a FORM but no constant — keep it ONE swept scalar with everything else held at the B0/B1 restore recipe.
