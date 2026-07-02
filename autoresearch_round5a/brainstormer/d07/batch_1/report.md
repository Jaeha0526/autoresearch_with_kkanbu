# Brainstormer Report — Stream `d07`, Batch 1

**Stream**: d07
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: distill-DAgger-with-invariance-head, coverage-vs-invariance factorial
- **Motivation**: "The whole point here is the Chollet worry made concrete. The privileged_rl cliff (0.16-density success collapsing to ~64%) is exactly the shape I distrust — a train-time crutch buying in-distribution competence, not density-invariance. On-policy DAgger correction will close part of that gap, but if I stop there I learn nothing about WHY: I can't tell a genuinely density-invariant LIDAR circuit from a memorized union of densities the queries happened to cover. A score I can't explain mechanistically isn't a real result to me. So the experiment has to be built as a control, not a horse race." (kkanbu, verbatim)
- **Concrete config**: privileged-obs TEACHER → LIDAR-only STUDENT distillation into the immutable core MLP (512,256,128). Correction-side mechanism is DAgger; respecting immutable #8, all student rollouts to gather correction queries happen ONLY at the fixed training density δ=0.04 (no OOD rollouts) — any OOD robustness must come from the aux head or the teacher, never from training-density variation. The aux head is the APRL-style density-invariant LIDAR encoding: distance-sorted KNN obstacle slots + bounded summary scalars, decorrelated from density by construction. Single-axis: the toggled lever is the aux head; the DAgger correction and the teacher are held fixed as the shared substrate.
  **Coverage≠invariance control (the experiment, not an afterthought)**: a 2-cell design holding query-density coverage IDENTICAL across both arms (same DAgger query budget, same δ=0.04 rollouts, same teacher, same seeds), toggling ONLY the invariance head — (A) DAgger-distilled student on raw LIDAR features; (B) same student with the APRL-style head spliced in. Because coverage is byte-for-byte matched, any OOD-tail gap between A and B is attributable to the invariance mechanism by construction, not to broader query coverage. 1+2 seed staging: lead seed first, two confirmation seeds on whichever arm clears the bar.
- **Expected outcome**: composite_weighted score (OOD-tail-heavy under the fixed evaluation weighting) must move. Arm B expected to recover a meaningful chunk of the privileged_rl cliff and land in the high-70s to low-80s composite, approaching the privileged_rl anchor of 85.83. The decisive number is the B−A gap on the OOD-weighted tail (target Δ ≥ ~5 composite points under matched coverage), not B's absolute score. If A and B are statistically indistinguishable, DAgger coverage alone explains everything and the invariance head does no work — itself a clean result.
- **Expected falsification**: "The density-invariance hypothesis for d07 is FALSIFIED if, under matched DAgger query-density coverage at δ=0.04, the OOD-tail-weighted composite of the invariance-head arm (B) does not exceed the raw-feature arm (A) by Δ ≥ 5 points across seeds." (kkanbu, verbatim)
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR only: aux head is an APRL-style LIDAR encoding; student perception stays LIDAR-only; teacher's privileged obs is a training-time signal, not a deployed input. (2) Loco frozen: distillation targets the navigation core MLP only; joint controller untouched. (3) Env fundamentals fixed: no change to physics/room/obstacle-gen. (4) Eval pipeline fixed: scored on composite_weighted six-density sweep. (5) Data scale fixed: distillation + matched DAgger query budget at ~10k scale; no 10× scale-up. (6) Core MLP (512,256,128) immutable: explicit distillation into it; aux head sits around the core. (7) Env V5: no new env variant introduced. (8) No curriculum: explicitly "all student rollouts ... happen ONLY at the fixed training density δ=0.04. No OOD rollouts." — the DAgger OOD-rollout trap is directly avoided. No flags raised; no kkanbu correction iteration needed.
- **Anchor reference**: `[privileged_rl]` — kkanbu narrowed the team-lead's `[privileged_rl, pil_control]` suggestion to privileged_rl alone (85.83), reasoning "I want the bar to be the sharp-cliff case the hybrid actually targets ... pil_control adds nothing to the test I care about; the cliff I'm trying to climb is the privileged teacher's." Implied bar = 85.83.
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d07 has no prior batch) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | distill-DAgger-with-invariance-head, coverage-vs-invariance factorial | Privileged-teacher → LIDAR-student DAgger distillation (queries at fixed δ=0.04) with a 2-cell coverage-matched toggle of an APRL-style density-invariant aux head; B−A OOD-tail gap isolates invariance from coverage; anchor privileged_rl (85.83). | filled |
