# Iteration 1 — Stream `d11`, Batch 2

## Prompt to kkanbu
(verbatim)

You are designing ONE single-knob tuning experiment for stream d11 (tuning-within-constraint), batch 2, of the Go1 LIDAR-navigation generalizability study. The websearcher has already committed the LEVER; your job is to author the concrete proposal (category, motivation, concrete config, expected outcome, expected_falsification) and confirm it is distinct from a sibling experiment. Below is the full context, then the immutables block you must respect, then the question.

=== SUMMARY SO FAR (verbatim) ===
[full contents of summary_so_far.md sections 1-6 — committed lever = fixed-constant DAgger beta-mixing ratio pi = beta*pi_teacher + (1-beta)*pi_student on the d07-B1 armA champion (87.28); teacher = privileged_rl-B0; everything frozen at d07 recipe; train delta=0.04 only; decay schedules + DART sigma rejected; d11-B1 falsified/net-harmful, revised mechanism = clutter/commitment not myopia, EMA best_step=0 ckpt confound; d07 open question = density-invariant circuit vs memorized union of delta=0.04 patterns]

=== IMMUTABLES BLOCK (program.md section 5 — design within these) ===
Your proposal MUST respect these program.md section 5 immutables. Do not design an experiment that varies any of them:
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy coefficient) are NOT curriculum and are permitted.
Additional tuning-stream constraint: No new losses, no new paradigms, no architectural changes. Single-knob only.

=== QUESTION ===
Propose ONE experiment attacking tuning within constraint, re-targeting the current cross-stream champion (d07-B1 armA, composite 87.28). The committed single knob is the FIXED-CONSTANT DAgger beta-mixing ratio. Return: category, motivation, concrete config (the exact beta value(s) to sweep), expected outcome (which metric, by how much vs champion 87.28 / delta=0.16 band 74.3%, mechanistically), expected_falsification (must encode (a) delta=0.16 rises >=~+4pp over the d07 champion AND (b) WITHOUT giving back the low-density bands delta=0.01-0.08), anchor_reference (the champion card_id string), and de-confliction (confirm whether the beta lever — state-distribution shaping — is DISTINCT from d10-B2's closing-speed-penalty REWARD term = objective-shaping). 3-seed protocol; check the EMA best_step=0 -> fall-back-to-latest checkpoint pathology per seed. If no compelling proposal, say so and propose skipped.

## kkanbu response
(verbatim — truncated at token limit at the end of "expected outcome"; expected_falsification / anchor_reference / de-confliction completed in iteration 2)

category: state-distribution shaping via DAgger beta-mixing (single-knob, tuning-within-constraint).

motivation: This is exactly the knob I want, because it sits on the one open question d07 left me with — is armA's DAgger circuit genuinely density-invariant, or just a memorized union of delta=0.04 patterns? beta controls *which states the student actually visits and gets relabeled on*, and it does so at pinned delta=0.04, so it never touches OOD coverage. That's the clean part: I'm not buying delta=0.16 with broader coverage (the Chollet worry I refuse to collapse), I'm probing whether more student-induced near-clutter approach states, densely relabeled by the privileged teacher, sharpen the reactive circuit the d11-B1 revision identified as the real failure — deep reach into the goal region, then a crash on the cluttered final approach. DART sigma was rightly rejected; its mechanism IS coverage-broadening, the exact confound. beta is the canonical single scalar and it isolates the state-distribution lever without confounding it.

concrete config: Single axis = the fixed-constant DAgger mixing beta in pi = beta*pi_teacher + (1-beta)*pi_student, held constant per run, swept across runs. Whatever armA's implicit beta was, I want a monotone-ish ladder that increases student control on both sides of it — I'd run beta in {0.75, 0.50, 0.25, 0.10}, anchoring against the armA baseline as the implicit-beta reference point. Lower beta = more student control = more self-induced near-clutter states surfaced and relabeled; 0.10 is my too-low probe for compounding error. EVERYTHING else frozen at the d07-B1 armA recipe: teacher = privileged_rl-B0, raw-LIDAR student, core MLP (512,256,128) immutable, training queries at delta=0.04 ONLY, no reward-weight changes, no architectural changes, eval pipeline untouched. 3-seed protocol; and per seed I check the EMA best_step=0 -> fall-back-to-latest pathology that manufactured a false myopia signature in d11-B1 — I will not let a degraded-final-checkpoint artifact masquerade as a beta effect.

expected outcome: The metric that should move is the delta=0.16 success band (champion 74.3%), with the composite (champion 87.28) as the aggregate read. If armA's circuit is reactive-but-undersharpened on the cluttered final approach, lowering beta toward ~0.25-0.50 should lift delta=0.16 by roughly +4 to +8 pp by relabeling exactly the near-clutter approach states the student visits (closest-approach medians were 4.6-8.1m, inside the empty-board capture radius). I expect a unimodal, not monotone, response: too-low beta (0.10) compounds error and should regress. If instead the circuit is already density-invariant, delta=0.16 stays flat across the sweep — which is itself the informative answer to d07's [TRUNCATED at token limit]

## Status
- Slot covered: partial (category, motivation, concrete config, expected outcome present; falsification + anchor_reference + de-confliction truncated)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
