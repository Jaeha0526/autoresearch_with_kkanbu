# Summary So Far — Brainstormer, Stream `d11`, Batch 2

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d11/batch_2/report.md` (2 iterations, kkanbu committed the lever in turn 2 = ENOUGH).

- **Committed single-knob lever**: tune the **fixed-constant DAgger beta-mixing ratio** — `pi = beta*pi_teacher + (1-beta)*pi_student` during on-policy DAgger rollouts — on the **d07-B1 armA distillation champion (87.28)**. Teacher = privileged_rl-B0; everything else FROZEN at the d07 recipe; train delta=0.04 only. beta in [0,1] is a FIXED constant per run, swept across runs. Decay schedules REJECTED (2 confounded DoF: rate + floor). [iteration_1.md, iteration_2.md]
- beta is the canonical single DAgger scalar (`pi=beta*pi_star+(1-beta)*pi_hat`); on-policy correction is "most adept ... especially close proximity" — i.e. the clutter regime that d11-B1 (revised) identified as the real delta=0.16 failure. [cite: roboticscenter.ai/glossary/dagger]
- **DART supervisor-noise sigma explicitly REJECTED** as the lever: sigma's mechanism IS coverage-broadening — the exact confound d07 holds fixed. beta at pinned delta=0.04 never sweeps OOD coverage, so it is a clean probe of d07's coverage-vs-invariance open question. [cite: arxiv 1703.09327]
- Field support for the high-beta "relabel self-induced near-contact states" mechanism: TRANSIC online-correction relabels exactly the failure states the student visits [arxiv 2405.10315]; Thinking Machines on-policy distillation (student trains on its OWN trajectories, teacher gives dense per-step labels) [thinkingmachines.ai/blog/on-policy-distillation].

## 2. Project conventions for this stream
Verbatim from program.md section 5 "Tuning (streams 10-11) defined by negation" and section 12.7:

- (5) "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- (5) "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned upfront; later batches re-target the current champion (12.7)."
- (12.7) "**Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time (read from the maintainer's `index.md`). Tuning still touches only hyperparameters, so any champion — including a d08/d09 exotic — is a legal target (grind its hyperparameters, not its architecture)."
- (12.7) "Eval pipeline immutability applies here too (5) — d10-d11 has no carveout to 'fix' eval bugs locally."
- (5) "Training distribution is fixed throughout training (no curriculum learning) ... Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
- **d11-B1** (`experiment_cards/d11/batch_1/B1.json`, status: complete): single-knob privileged_rl A/B, discounting 0.9951->0.985 (shorten effective horizon ~204->~67 steps), anchor privileged_rl-B0 (85.83).
  - **Verdict: FALSIFIED + net-harmful** at 3-seed: composite 65.48 +/- 14.22 (delta = -20.35 pp, CI entirely below anchor). The myopia hypothesis is DEAD.
  - **Revised mechanism (part 6, 3-seed kkanbu re-analysis)**: the delta=0.16 failure is **clutter / commitment, NOT value-horizon myopia**. At comparable (peak-ckpt) quality, gamma=0.985 reaches deep INTO the goal region and crashes on the cluttered final approach (seed_2 collision closest-approach median 8.1m / 90% inside the 15.9m capture radius; seed_3 median 4.6m / 98% inside; timeout ~0). The original capture-radius-myopia bound was fit on a single degraded checkpoint and is retired as confounded.
  - **CRITICAL confound carried forward (part 5/6)**: the **EMA best_step=0 -> fall-back-to-latest checkpoint pathology**. seed_1 never beat the restored B0 -> brax wrote no step-0 dir -> eval fell back to the LATEST (most-degraded, reward 97.6) ckpt -> manufactured a myopia signature out of a merely degraded checkpoint. **Must be checked PER SEED** on every restore-continuation / best-tracking stream.
- d11 anchor JSON (`state/anchors/d11.json`): not present (empty). d11 stream state JSON: not present.

## 4. Cross-stream R5 cards relevant to this stream
- **d07-B1** (`experiment_cards/d07/batch_1/B1.json`, status: complete — **CHAMPION, the re-target**): privileged-teacher -> LIDAR-student DAgger distillation, queries at fixed delta=0.04, 2-cell coverage-matched toggle of an APRL invariance head. **armA (raw-LIDAR DAgger-only) = 87.28 +/- 0.56** (CI [86.89, 88.00]); +1.45 pp over privileged_rl anchor (85.83); at delta=0.16, armA 74.3% vs anchor 64.0% = **+10.3 pp cliff recovery**. armB (APRL head) = 75.74, DECISIVELY FALSIFIED (head HURTS, -11.54). Open question d07 leaves: is armA's DAgger circuit genuinely density-invariant, or a memorized union of delta=0.04 patterns? — exactly what a beta-at-fixed-delta sweep probes.
- **d10-B1** (complete): single-axis PPO entropy-coefficient tune, composite 84.80 +/- 1.22. (De-confliction context: d10 attacks objective/optimization-side knobs; d11-B2's beta is a state-distribution knob.)
- d09-B1 (complete, single-seed ON=46.1/OFF=77.6 aux-head, falsified-direction), pil_trajectory-B1 (complete, 63.54 +/- 1.50) — neither directly informs the beta lever; listed for leaderboard completeness only.

## 5. Reopen candidates in this stream
None. d11-B1 has `reopen_candidate: false`. No prior-batch skipped cards carry `reopen_candidate: true`.

## 6. What is UNKNOWN
The single most valuable open questions for kkanbu's beta-mixing proposal:
- **Does beta help at all at pinned delta=0.04?** d07's open question: is armA's DAgger circuit already density-invariant (so changing WHICH delta=0.04 states get teacher-labeled does nothing at the OOD tail), or is it a memorized union of delta=0.04 patterns (so surfacing more student-induced near-contact states lifts delta=0.16)? beta at fixed delta never varies OOD coverage — this is the clean isolation.
- **Direction of the effect**: lower beta = more student control = more self-induced near-clutter approach states surfaced and relabeled (the d11-B1 revised clutter/commitment failure mode). But too-low beta risks compounding-error / the student visiting garbage states the teacher can't usefully correct. What beta value(s), and is the prediction "delta=0.16 up" monotone in (1-beta) or unimodal?
- **The low-density regression guard**: does pushing beta toward more student control trade away the clean low-density bands (delta=0.01-0.08, where armA is 90-99%)? The falsifier requires delta=0.16 up >=~+4pp WITHOUT giving back delta=0.01-0.08.
- **De-confliction confirmation**: kkanbu must confirm beta (state-distribution shaping: which failure states get teacher labels) is a DIFFERENT organ from d10-B2 (closing-speed-penalty REWARD term: objective-shaping). Different mechanism, no overlap.
- **Methodology**: 3-seed before any sub-2pp claim; the EMA best_step=0 -> fall-back-to-latest ckpt pathology MUST be checked per seed (it confounded d11-B1).
