# Iteration 1 — Stream `d10`, Batch 2

## Prompt to kkanbu
(verbatim — sent with learn=False, new session)

You are designing ONE experiment slot for Round-5a stream `d10` (tuning within constraint), batch 2. d10 is a tuning stream: later batches re-target the current champion card and grind ONE hyperparameter, no architecture/paradigm/loss changes.

=== summary_so_far.md (verbatim) ===
[full contents of brainstormer/d10/batch_2/summary_so_far.md sections 1-6, verbatim — see that file]

=== Tuning candidates (non-skipped COMPLETE cards across all streams, with composite) ===
- d10-B1: composite 84.80 (3-seed) — pure_rl PPO restore-continuation recipe. CURRENT highest-composite COMPLETE card.
- d09-B1: composite ~77.6 (complete).
- (offline_rl-B0 / pil_control-B0 / pil_trajectory-B0 / privileged_rl-B0 / pure_rl-B0 are re-anchored baselines, lower.)
- Higher-composite siblings d06-B1 / privileged_rl-B1 / d09-B2 are NOT yet `complete` (reviewed_suggest/reviewed_pass/analyzing) so are not yet champion-eligible per §12.7.

=== IMMUTABLES BLOCK (program.md §5 — your proposal MUST respect all 8; do not vary any) ===
Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
1. Perception: LIDAR only — no depth, camera, or RGB features. (§5 "Perception modality")
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it. (§5 "Locomotion layer")
3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic. (§5 "Environment fundamentals")
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies. (§5 "Evaluation pipeline")
5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up. (§5 "Training data scale")
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free. (§5 "Network hidden sizes")
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant. (§5 "Env")
8. No curriculum — training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted. (§5 "Training distribution is fixed throughout training")
Also for d10 specifically: this is a tuning stream — ONE swept scalar coefficient, no new paradigm, no architectural change, restore-continuation from pure_rl-B0's 014959 checkpoint as in B1.

=== YOUR TASK ===
Propose one experiment attacking tuning within constraint. Per program.md §5: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair." In this LATER batch, re-target the current champion = the highest-composite `complete` card across all streams — return `anchor_reference` as that card_id (e.g. "d10-B1"); the bar is that card's composite. The committed territory (websearch) is a single-coefficient soft inverse-TTC reward penalty on the pure_rl restore recipe.

Return: category; motivation; concrete config (the inverse-TTC reward term: what the single swept scalar coefficient multiplies, the LiDAR-range gate, what is held fixed at the B1/B0 recipe, the restore checkpoint; note the coefficient magnitude must be piloted since there is no literature constant); expected outcome (which metric should move, by how much vs the champion card, and why); expected_falsification (one sentence; MUST include both the "delta0.16 rises >=~+4pp WITHOUT giving back delta0.12" genuine-lift check AND a "no regression at the low-density bands delta0.01-0.08" global-slowdown / mirror-image guard); anchor_reference (the champion card_id). If you need more context, say what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

## kkanbu response
(verbatim; note: response truncated by max_tokens mid-`expected_falsification`, and `anchor_reference` not yet emitted — resolved in iteration 2)

category: reward-shaping single-coefficient sweep (closing-speed commitment penalty)

motivation: B1's entropy knob bought delta0.12 (+11pp) but gave back delta0.16 (-3pp) — that's a coverage-window-slide, not the density-invariant competence I actually care about. The mechanism diagnosis is sharp and it's exactly the kind of orphan-result-converging-into-an-intuition I trust: the delta0.16 failures are collision-dominated, zero timeouts, 70% charging through 1-2 low-clutter obstacles at +68% closing speed. That's not a cornered-agent problem, it's a reactive-braking COMMITMENT problem. So the right knob attacks closing-speed-at-short-range directly, holding everything else at the B1/B0 recipe. I want the cheapest single-axis lever that could induce genuine reactive competence rather than just sliding the window again.

concrete config: Restore-continuation from pure_rl-B0's 014959 checkpoint (same as B1). Add ONE reward term to the PPO objective: penalty = -k * closing_speed * 1[min_beam_range < d_gate], where closing_speed is the component of velocity toward the nearest obstacle and the gate is a short fixed LiDAR range. The single SWEPT scalar is k (the penalty coefficient). Hold the gate d_gate fixed in the recipe (don't co-sweep two knobs — that defeats the single-axis control), and hold entropy_cost at the B0 value — explicitly do NOT re-tune entropy, since that's the falsified lever. Everything else (LR, batch, network core 512/256/128, training density delta=0.04, demos, env) frozen. Because there is NO literature constant for k, I pilot it: a small single-seed range-sweep first (a few values spanning under- to over-braking) to locate the band that lifts delta0.16 without globally over-braking, THEN run the chosen k at 3 seeds against the champion. Pilot, don't pin blindly.

expected outcome: At the right k, delta0.16 success should rise >=~+4pp vs the d10-B1 champion (currently ~73 at delta0.16 per the B0 anchor mapping) while delta0.12 holds — composite roughly flat-to-modestly-up, since the gain is a tail fix not a global shift. I'm honestly more interested in the per-density shape than the composite number: a genuine fix shows up as delta0.16 lifting WITHOUT delta0.12 sagging and WITHOUT the low bands moving. Note the load-bearing caveat: this penalty is action-dependent, so it is NOT Ng-1999 policy-invariant — I'm not borrowing any invariance proof. The 'genuine fix' verdict rests ENTIRELY on the per-density falsifier.

expected_falsification: The closing-speed-commitment hypothesis for d10-B2 is FALSIFIED if, at the piloted k, delta0.16 success does NOT r[TRUNCATED by max_tokens]

## Status
- Slot covered: partial (category/motivation/config/expected-outcome complete; expected_falsification truncated; anchor_reference not emitted)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
- Immutables self-check (on config so far): all 8 clear — (1) LIDAR-only: gate uses min_beam_range (LiDAR), no camera/depth — OK. (2) Loco frozen: PPO restore-continuation, no loco gradients — OK. (3) Env fundamentals: env frozen — OK. (4) Eval pipeline: six-density sweep unchanged — OK. (5) Data scale: pure_rl, no demo scale-up — OK. (6) Core MLP: explicitly frozen 512/256/128 — OK. (7) Env V5: frozen — OK. (8) No curriculum: training delta=0.04 fixed; penalty coefficient k constant across training steps within a run (swept across runs, not within), gate fixed; reward-term addition is an allowed objective change, constant across training — OK.
