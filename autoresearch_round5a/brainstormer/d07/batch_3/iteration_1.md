# Iteration 1 — Stream `d07`, Batch 3

## Prompt to kkanbu
(verbatim)

You are designing ONE experiment for stream `d07` (the CHAMPION stream), batch 3. Below is the full packaged context (summary_so_far.md), then the program.md §5 immutables you must respect, then the available paradigm anchors, then the question.

=== summary_so_far.md ===
[full contents of brainstormer/d07/batch_3/summary_so_far.md embedded verbatim — see that file]

=== program.md §5 IMMUTABLES (your proposal MUST respect these; do not design an experiment that varies any of them) ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

=== AVAILABLE ANCHORS (for anchor_reference; all non-provisional, none abandoned) ===
- pure_rl: 83.00
- privileged_rl: 85.83
- offline_rl: 62.98
- pil_control: 78.72
- pil_trajectory: 63.39
No abandoned streams.

=== QUESTION ===
Propose one experiment for cross-paradigm combination or improvement on stream d07. Per your turn-2 ENOUGH commitment, this is the auxiliary OUTPUT-side velocity-command regulator (TTC/collision-cone-gated, decel-capped, fall-rate-guarded) on the champion d07-B1 armA recipe. Drive it to ONE single-axis proposal.
Return concretely: category; motivation; concrete config (gate form, what is regulated, train-time aux head vs inference-time filter, the ONE swept coefficient + sweep values, fall-rate guard, what is held FIXED = frozen champion d07-B1 armA recipe, and the single axis that differs); expected outcome (which metric moves, by how much vs champion 87.28 and δ0.16 ~74.3%); expected_falsification (the PER-DENSITY two-sided falsifier: δ0.16 ≥ ~+4pp AND no give-back at δ0.12 AND no regression at δ0.01–0.08 AND fall-rate not worse); anchor_reference (1–2 paradigm stream names; threshold = max of referenced anchor means).
If you need more context, say what you need. If no compelling proposal exists, propose skipped with reason.

## kkanbu response
(verbatim; note: response truncated at "anchor" by the token limit — anchor_reference retrieved in iteration 2)

category: output-side collision-cone velocity-command regulator (inference-time filter, single selectivity scalar)

motivation: B2's mechanism work is the load-bearing thing here — at δ0.16 both arms sit in a knife-edge margin regime where ~76% of episodes hover near min-clearance and outcomes are coin-flips at identical operating points. That tells me this is a MARGIN limit, not a competence limit, so no amount of scene-coverage moves it — the lever has to be the reactive operating point itself. I want to toggle ONE thing that directly shifts the margin distribution and then ask the only question I actually trust: does the knife-edge mass at δ0.16 genuinely thin, or did I just slide the competence window down? d10-B2 already taught me the way this fails — a blunt closing-speed penalty converts collisions into falls because the frozen gait can't absorb the decel. So the regulator has to fire only on the conflict geometry, cap how hard it commands, and carry a fall-rate guard. And critically I hold the distilled circuit FIXED — an inference-time output filter, not retraining — because that's the clean control that isolates 'reactive operating point' from 'the policy relearned something.'

concrete config: Inference-time output filter wrapped around the frozen champion d07-B1 armA student (privileged_rl-B0 teacher → raw-LIDAR DAgger student into the immutable (512,256,128) core, δ=0.04 queries, build 59f96ec — all FROZEN, zero gradients, zero retraining). Gate = collision-cone, NOT a raw distance/TTC threshold: for each of the 64 beams compute closing speed along that bearing as the projection of the emitted body-frame (v_x,v_y) onto the beam direction; a beam is 'in cone' iff closing speed > 0 AND inverse-TTC (closing_speed / beam_range) exceeds a threshold τ. The filter fires only on in-cone beams, so it is structurally silent in open field / low density (this IS the over-braking guard by construction — u*=0 when no cone is active). What is regulated: a cap on the commanded forward speed along the worst in-cone bearing, v_cmd ← min(v_cmd, λ·beam_range·(decel_budget)^½)-style envelope, paired with a decel-cap that bounds the per-step command change |Δv_cmd| ≤ Δ_max set to the loco controller's measured absorbable budget (so the gait stays in envelope — the direct countermeasure to d10-B2). The ONE swept coefficient is the cone-selectivity threshold τ (inverse-TTC gate), the single scalar that tunes how proactively the cone fires; sweep τ ∈ {0.5, 1.0, 1.5, 2.5} s⁻¹ (loose→tight). Everything else — Δ_max, the cap form — is held FIXED at piloted values; only τ varies. Fall-rate guard: per-density fall fraction is logged as a first-class metric and any τ that raises δ0.16 fall-rate above the champion's is disqualified regardless of composite, because B2/d10-B2 taught me the give-back hides in falls, not collisions. THE SINGLE AXIS that differs from the champion: the presence and selectivity (τ) of the collision-cone output filter on the emitted velocity command — the underlying policy weights are byte-identical.

expected outcome: I expect δ0.16 success to move from ~74.3% to ~78–80% (≈+4–6pp) at the right τ, with composite lifting from 87.28 toward ~89 — but I'm genuinely uncertain it clears the CI-above-87.28 bar, because B2 found the δ0.16 composite is RNG-dominated and the d11-B2 tie at 87.96 sits in the same noise band. The mechanism prediction I actually care about is sharper than the headline: the knife-edge margin mass at δ0.16 (the ~76% near-min-clearance fraction) should THIN, and the ~32/100 outcome-flips should drop, while δ0.01–0.08 stay flat because the cone never fires in open field. If composite moves but the margin mass doesn't thin, that's not a real result to me — it's a window-slide wearing a costume.

expected_falsification: The hypothesis that the δ0.16 ceiling is a margin limit closeable by an output-side collision-cone regulator on stream d07 is FALSIFIED if, at the best τ, δ0.16 success does not rise by ≥~+4pp OR δ0.12 gives back any of that gain OR any of δ0.01–0.08 regresses OR the δ0.16 fall-rate comes in worse than the frozen champion's.

anchor[TRUNCATED — see iteration 2]

(graph confidence 0.643; llm_confidence 0.70; flagged=false)

## Status
- Slot covered: yes (proposal complete; anchor_reference field truncated by token limit — retrieved in iteration 2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
