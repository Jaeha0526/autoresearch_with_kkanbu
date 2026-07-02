# Brainstormer Report — Stream `d11`, Batch 2

**Stream**: d11
**Batch**: 2
**Total iterations**: 3
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist)

## Slot
- **Category**: state-distribution shaping via DAgger beta-mixing (single-knob, tuning-within-constraint). [iteration_1.md]
- **Motivation** (kkanbu, verbatim): "This is exactly the knob I want, because it sits on the one open question d07 left me with — is armA's DAgger circuit genuinely density-invariant, or just a memorized union of delta=0.04 patterns? beta controls *which states the student actually visits and gets relabeled on*, and it does so at pinned delta=0.04, so it never touches OOD coverage. That's the clean part: I'm not buying delta=0.16 with broader coverage (the Chollet worry I refuse to collapse), I'm probing whether more student-induced near-clutter approach states, densely relabeled by the privileged teacher, sharpen the reactive circuit the d11-B1 revision identified as the real failure — deep reach into the goal region, then a crash on the cluttered final approach. DART sigma was rightly rejected; its mechanism IS coverage-broadening, the exact confound. beta is the canonical single scalar and it isolates the state-distribution lever without confounding it." [iteration_1.md]
- **Concrete config** (kkanbu, verbatim): "Single axis = the fixed-constant DAgger mixing beta in pi = beta*pi_teacher + (1-beta)*pi_student, held constant per run, swept across runs. Whatever armA's implicit beta was, I want a monotone-ish ladder that increases student control on both sides of it — I'd run beta in {0.75, 0.50, 0.25, 0.10}, anchoring against the armA baseline as the implicit-beta reference point. Lower beta = more student control = more self-induced near-clutter states surfaced and relabeled; 0.10 is my too-low probe for compounding error. EVERYTHING else frozen at the d07-B1 armA recipe: teacher = privileged_rl-B0, raw-LIDAR student, core MLP (512,256,128) immutable, training queries at delta=0.04 ONLY, no reward-weight changes, no architectural changes, eval pipeline untouched. 3-seed protocol; and per seed I check the EMA best_step=0 -> fall-back-to-latest pathology that manufactured a false myopia signature in d11-B1 — I will not let a degraded-final-checkpoint artifact masquerade as a beta effect." [iteration_1.md]
- **Expected outcome** (kkanbu, verbatim): "The metric that should move is the delta=0.16 success band (champion 74.3%), with the composite (champion 87.28) as the aggregate read. If armA's circuit is reactive-but-undersharpened on the cluttered final approach, lowering beta toward ~0.25-0.50 should lift delta=0.16 by roughly +4 to +8 pp by relabeling exactly the near-clutter approach states the student visits (closest-approach medians were 4.6-8.1m, inside the empty-board capture radius). I expect a unimodal, not monotone, response: too-low beta (0.10) compounds error and should regress. If instead the circuit is already density-invariant, delta=0.16 stays flat across the sweep — which is itself the informative answer to d07's [open question]." [iteration_1.md / iteration_2.md]
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that beta state-distribution shaping (re-weighting which failure states get teacher labels) induces a genuinely density-invariant LIDAR circuit is FALSIFIED if delta=0.16 success does not rise by >=~+4pp over the d07 champion's 74.3% (i.e. fails to reach ~78%+) at matched query-density coverage, OR if that lift is bought back by any regression at the low-density bands delta=0.01-0.08 — a global-slowdown / coverage-window-slide rather than a true per-density lift is itself a falsification, not a partial success." [iteration_2.md]
- **Immutables self-check**: pass — all 8 program.md section 5 immutables respected (positive evidence per item in iteration_3.md). Key item #8 (no curriculum): beta is a FIXED constant for the duration of each run, swept only ACROSS runs; training density stays pinned at delta=0.04 with no within-run schedule — a state-mixing constant, not a curriculum. No VIOLATION, no can't-tell flagged; no kkanbu revision needed.
- **Anchor reference**: "d07-B1 armA" — the re-targeted champion card_id (highest-composite complete card across all streams, 87.28 +/- 0.56). kkanbu initially returned "d10-B1" (84.80) reconstructed from a stale "highest-composite complete" memory; corrected to "d07-B1 armA" after a neutral factual leaderboard clarification. [iteration_3.md]
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal body); [iteration_2.md](iteration_2.md) (falsification + de-confliction); [iteration_3.md](iteration_3.md) (anchor_reference correction + immutables self-check).

## De-confliction with d10-B2 (kkanbu, verbatim)
"The two are distinct levers operating on different objects. The beta lever shapes the STATE DISTRIBUTION — it changes which failure states receive teacher labels in the distillation target, i.e. it touches the data/supervision side; d10-B2's closing-speed penalty is a REWARD term that reshapes the training OBJECTIVE itself. One alters what the student is taught about, the other alters what the policy is rewarded for, so they do not overlap — though I'd want the per-density falsifier, not any borrowed separation argument, to be what actually adjudicates whether each is a genuine fix." [iteration_2.md] => CONFIRMED DISTINCT.

## Methodology carry-over (must travel with the card)
- 3-seed protocol; no sub-2pp claim on a single seed.
- Per-seed check of the EMA best_step=0 -> fall-back-to-latest checkpoint pathology (it confounded d11-B1: a degraded final checkpoint manufactured a false myopia signature). A degraded checkpoint must not masquerade as a beta effect.

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | state-distribution shaping via DAgger beta-mixing | Sweep the fixed-constant DAgger beta in {0.75,0.50,0.25,0.10} on the d07-B1 armA distillation champion (teacher=privileged_rl-B0, raw-LIDAR student, delta=0.04 queries, all else frozen); probe whether re-weighting which near-clutter failure states get teacher labels lifts delta=0.16 >=+4pp without regressing delta=0.01-0.08. | filled |
