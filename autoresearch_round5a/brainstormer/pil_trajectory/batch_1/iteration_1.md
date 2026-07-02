# Iteration 1 — Stream `pil_trajectory`, Batch 1

## Prompt to kkanbu
(verbatim — full context block + §5 immutables block + tailored question)

You are being consulted to design ONE experiment for the `pil_trajectory` stream, batch 1, of a quadruped-navigation research program. Below is the full context, then the immutables you must respect, then the question.

[SUMMARY SO FAR block: the complete contents of summary_so_far.md sections 1–6 were pasted verbatim — websearch findings (action_history_len k>0 start k=1; lookahead_index smoothness/reactivity sweep; Sphinx waypoint-reactivity anomaly arXiv 2412.05426), program.md §12.5 verbatim anchors, the B0 recipe + 63.39 anchor (dense tiers 0.08/0.12/0.16 = 62/48/45; per-density 0.01:98|0.02:94|0.04:77|0.08:62|0.12:48|0.16:45), the k=0-vs-k=1 confound caveat, and the §6 UNKNOWNs.]

The immutables block was sent to kkanbu VERBATIM as follows:

> Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> Additional hard constraints for this slot: trajectory_scale stays 5.0; no re-collected demos (slice from the canonical k=3/75D bundle); the proposal must be a single-axis MODIFICATION of the ACTUAL B0 recipe above, scored against the 63.39 anchor.

QUESTION: Propose ONE experiment in PIL-Trajectory. Probe a trajectory-action-space tweak (e.g. lookahead_index, action_history_len, MAF interaction). Note the §12.5 known-issue: trajectory mode currently underperforms velocity — treat this as an OPEN question, not a presumed property. Return: category, motivation, concrete config (single axis vs the actual B0 recipe; state what differs and what stays identical), expected outcome (which density tiers move, by how much vs 63.39, why), expected_falsification (one sentence), anchor_reference (null for this paradigm stream — confirm). If you need more context, say so. If no compelling proposal, propose `skipped` with a reason.

## kkanbu response
(verbatim, turn 1 — NOTE: response truncated mid-sentence at the expected_falsification field; completed in iterations 2–3)

"I'll run the k=0→k=1 action-history mutation, because that's the one axis where I actually have a falsifiable disagreement to resolve — and the design is beautiful precisely because the anchor already supplies the matched k=0 control, so I don't have to spend a second run reconciling the obs-dim confound. The whole point of training at a single density (δ=0.04) and evaluating across all six is to ask whether competence holds out of distribution; the 63.39 composite lives in the weighted dense tiers (0.08/0.12/0.16 at 62/48/45), and §13.6 tells me action history is the principled fix for memoryless oscillation. But I refuse to presume it works. The real reason this experiment is worth running is the Sphinx anomaly: if k=1 does NOT recover the dense tiers, that resistance is the signal — it means the trajectory head's clutter weakness is a waypoint-action reactivity problem, not a memorylessness one, and that's a mechanistic distinction I care about far more than the score itself.

**category:** action-history-single-axis (k=0→k=1)

**motivation:** Disambiguate whether trajectory-mode's dense-tier collapse is memoryless decision-oscillation (curable by k=1, per §13.6) or an irreducible sparse-waypoint reactivity deficit (Sphinx, NOT curable). The anchor is k=0, so this single mutation gets its matched control for free.

**concrete config — what differs from B0:** action_history_len = 0 → 1, which takes obs 66D → 75D (sliced from the canonical k=3/75D bundle, no re-collection; TrajectoryPolicyNetwork's input layer auto-adapts). **Identical to B0:** algorithm=bc_trajectory, env=Go1NavigationForestEnvV5, policy_type=trajectory, trajectory_horizon=10, output_dimension=20, trajectory_scale=5.0, core MLP [512,256,128]+LIDAR attention, lr 1e-3 CONSTANT, batch 1024, seed 42, warmup 0, min_lr_ratio 0.01, patience 20, early-stopping on, no lidar_augment, no aux proximity, restore=null. Eval lookahead_index pinned consistent with train — do NOT also touch lookahead in this run, that would break single-axis attribution.

**expected outcome:** If memorylessness is the bottleneck, the dense tiers move most — I'd expect 0.08/0.12/0.16 to gain roughly +5 to +12 points each (the smoothing recovers oscillation-induced collisions in clutter), with the sparse tiers (0.01/0.02) essentially flat since they were never oscillation-limited. Composite should clear ~68-72 vs 63.39. The low tiers staying flat while dense tiers move is itself the diagnostic shape that tells me it's a memory effect and not a global capacity bump.

**expected_falsification:** The hypothesis that trajectory-mode's dense-t[TRUNCATED]"

## Status
- Slot covered: yes (category/motivation/config/expected-outcome complete; falsification truncated — completed in iter 2–3)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
