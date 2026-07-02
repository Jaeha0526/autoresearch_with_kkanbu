# Iteration 1 — Stream `d10`, Batch 3

## Prompt to kkanbu
You are designing ONE experiment for stream `d10` (TUNING within constraint), batch 3, in the Round-5a Go1 LIDAR-navigation autoresearch loop. I am the brainstormer; I package context and record your proposal verbatim — I do not author or rank it. Below is the full context, then the immutables you must design within, then your question.

[SUMMARY SO FAR — full contents of summary_so_far.md pasted verbatim: §1 websearch findings (inverse-TTC gate form confirmed; decel-budget empirical-not-borrowable; second knob ruled out as new mechanism; strategic tension escalated), §2 program.md §12.7 + §5 tuning-by-negation verbatim, §3 within-stream cards d10-B1/d10-B2 + B2 part-7 verbatim prescription, §4 champion d07-B1=87.28 / d11-B2=87.96 tie, §5 no reopen candidates, §6 the five unknowns.]

IMMUTABLES — your proposal MUST respect these program.md §5 immutables. Do NOT design an experiment that varies any of them:
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
ADDITIONAL d10 tuning-by-negation constraint (§12.7): "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair." Re-shaping the form of an EXISTING reward-shaping term is permitted (reward structure is a free RL knob, §5); introducing a NEW loss objective or a NEW control mechanism is not.

QUESTION (d10/d11 tuning, later batch): Propose ONE experiment attacking tuning within constraint. In this LATER batch, re-target the current champion = the highest-composite complete card across all streams. Return anchor_reference as that champion's card_id (the bar is that card's composite). Return: category, motivation, concrete config (the precise gate form, the ONE swept coefficient and its pilot range, the frozen baseline recipe it mutates, and your resolution of the decel-cap question — is it a tunable reward parameter, folded into the gate, or a diagnostic-only guard), expected outcome (which density should move, by how much vs the champion bar, and why), expected_falsification (one sentence: "Hypothesis H about stream d10 is FALSIFIED if metric M does not move by Δ" — make it the two-sided per-density δ0.16 form WITH the explicit fall-rate guard), and anchor_reference (the champion card_id string). First resolve the STRATEGIC TENSION (unknown #1) explicitly before fixing the slot form. The 1+2 seed staging protocol applies. If no compelling proposal exists, say so and propose `skipped` with reason.

## kkanbu response
First, the strategic tension — I resolve it for (i): B3 grinds the inverse-TTC lever on d10's OWN pure_rl PPO lineage and scores it against the champion bar 87.28, rather than re-targeting a hyperparameter of the DAgger distillation champion. The reason is methodological, not just convenient: §12.7's re-target rule sets the BAR (the composite to beat), but the inverse-TTC reward-shaping term is a PPO objective lever — it has no meaning inside a BC/DAgger distillation loss. Bolting a closing-speed reward term onto a distillation objective would BE a new mechanism on that lineage, which tuning-by-negation forbids. The honest move is to keep grinding the lever that actually exists for my paradigm and let it be scored against the higher bar — I'd rather know cleanly whether the PPO branch can close ~3pp to the champion through a genuinely targeted penalty than fabricate a knob that doesn't belong on the champion's architecture. The anchor is the champion; the recipe stays mine.

Category: targeted-selectivity reward reshaping (single-coefficient). Motivation: B2 proved the penalty is REAL but UNTARGETED — at δ0.16, raising k drove collisions monotonically down (40→13%) but FALLS monotonically up (1→19%), success FLAT ~68. That's a rescue/ruin balance point, not a coverage wall, and the giveback hides in falls, exactly as I flagged. So the form must become SELECTIVE on the conflict signal itself. Concrete config: replace B2's blunt `-k·closing_speed·1[range<1.0m]` with a smooth inverse-TTC term `-k · (closing_speed / (range + ε))`, i.e. penalty ∝ inverse-TTC with a fixed ε (say 0.2m) to bound it near contact and NO hard distance indicator — the exponential/smooth proximity gating replaces the cliff at 1.0m so the term fires graded on conflict severity, not a binary range trip. ONE swept scalar = k, the selectivity coefficient, piloted over a small range bracketing B2's peak (k ∈ {0.25, 0.5, 1.0}, refine after the 1-seed pilot). Everything else frozen at the pure_rl-B0 014959 restore recipe, restore-continuation as in B1/B2. On the decel-cap: I resolve it as (c) — DIAGNOSTIC-only fall-rate guard. The websearch is right that a jerk/decel bound is a NEW control mechanism and violates tuning-by-negation; I won't smuggle in a second knob. The smooth inverse-TTC form is itself the over-braking guard by construction (it ramps the penalty gradient rather than slamming it at a threshold), and the loco-controller's absorbable budget enters only as the measured fall-rate threshold in the falsifier, not as a tunable.

Expected outcome: δ0.16 success should move — that's the band the lever targets. I expect [TRUNCATED at token cap; continued in iteration_2.md]

## Status
- Slot covered: partial (design complete through concrete config + decel-cap resolution; expected outcome / falsification / anchor truncated by token cap)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in stream)
- Extra context kkanbu requested: none
- Strategic tension (unknown #1): RESOLVED for (i) — grind inverse-TTC on d10's OWN PPO lineage, scored against champion bar
