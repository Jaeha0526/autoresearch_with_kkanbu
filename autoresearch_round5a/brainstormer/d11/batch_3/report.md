# Brainstormer Report — Stream `d11`, Batch 3

**Stream**: d11
**Batch**: 3
**Total iterations**: 2
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no reopen candidates in this stream)

## Slot
- **Category**: BC-label relabel — single-scalar deterministic target transform (tuning-within-constraint, DAgger-student stream).
- **Motivation** (kkanbu, verbatim): "the clearance-gated v_x relabel … relabel the teacher's commanded forward-speed BC target … because 100% of the 69 collisions were brake-avoidable and we're inserting the pre-contact braking the policy currently omits." This targets the FORWARD-SPEED-CHANNEL BLIND SPOT that six independent streams (incl. d11-B2 β-mixing, just falsified) all left flat at δ=0.16; the prior d11 levers (horizon γ, β-mixing) were orthogonal to it. The blunt sibling version (d10-B2 global PPO closing-speed penalty) failed by converting collisions into falls, so the lever must be inverse-TTC/clearance-gated, decel-capped to the frozen loco budget, and fall-rate-guarded.
- **Concrete config** (kkanbu, verbatim where load-bearing): Relabel the teacher's commanded forward-speed BC target as `v_x_new = v_x * sigmoid-gated decel factor`, where the gate fires on short-range **inverse-TTC** (TTC = closest-beam-range / closing-speed). The **SINGLE swept scalar is the decel-cap fraction κ** — how far down the gated target is allowed to fall — swept over **{1.0 (control), 0.85, 0.7, 0.55}**. Everything else **frozen at the d07-B1 armA recipe**: teacher = privileged_rl-B0, raw-LIDAR student, δ=0.04 queries, same BC loss, same core MLP (512,256,128), same optimizer schedule. **Decel-cap ↔ loco budget**: "the per-step v_x decrement is bounded so the implied deceleration never exceeds what gives the ~0.12m stop distance the kinematic test showed the frozen loco can absorb at ~1.2 m/s — a softened target, never a hard stop." **Fall-rate-guarded**: "fall rate is a first-class tracked metric per density, not just composite."
  - **Load-bearing PRECONDITION recorded on the card** (kkanbu, verbatim): a prerequisite probe (NOT a hard pre-launch blocker) — on saved δ=0.16 rollouts, plot the teacher's commanded v_x vs inverse-TTC against the student's over the same short-range window. "If the teacher already brakes for clearance and the student fails to copy it, the relabel is the WRONG fix — that's a distillation-fidelity failure, not a label-value problem … Only if the teacher ALSO charges in — blind spot INHERITED — is relabeling the right lever." kkanbu's turn-2 ruling: "Record it on the card so the design reflects that the probe is load-bearing and runs first — but the slot is filled, not skipped pending measurement." The mechanism-analyzer/starter runs it as the first step; the relabel sweep proceeds conditionally on its outcome.
- **Expected outcome** (kkanbu, verbatim): "at the right κ, delta=0.16 success lifts from 74.3 toward the high-70s/low-80s (target >=+4pp) … composite should edge above the 87.28 bar but I expect the real action is in the tail, and the open risk is the low-density THROUGHPUT cost — too aggressive a κ over-brakes everywhere and regresses delta0.01-0.08, the mirror-image trap."
- **Expected falsification** (kkanbu, verbatim, turn 2): "Hypothesis that a clearance-gated decel-budget reward induces genuine reactive braking competence on stream d11 is FALSIFIED if delta=0.16 success does not rise by >=+4pp over the 74.3 tail WITHOUT (a) giving back delta=0.12, (b) regressing any of the low-density bands delta=0.01-0.08, AND (c) without the delta=0.16 fall rate climbing — since d10-B2 taught me the giveback hides in falls, not collisions, a delta=0.16 gain bought by converting collisions into braking tip-over falls counts as falsified, not rescued." (Wording note: kkanbu said "reward" here; the canonical lever per turn-1 is a BC-LABEL transform — same BC loss, transformed v_x target — which kkanbu explicitly justified as no-new-loss. "Reward" is loose naming of the same gated-decel mechanism.)
- **Immutables self-check**: pass — all 8 §5 immutables + the tuning negation respected (positive evidence below).
  1. LIDAR only: student is the d07-B1 armA raw-LIDAR net, unchanged; relabel touches the v_x TARGET, not the LIDAR input — OK.
  2. Locomotion frozen: relabel modifies the BC target only; no gradients into loco; the decel-cap merely REFERENCES the loco's absorbable budget as a bound, does not modify the frozen ckpt — OK.
  3. Environment fundamentals: δ=0.04 queries, physics, 30×30 m room, obstacle-gen all untouched — OK.
  4. Evaluation pipeline: six-density sweep + fixed composite weighting untouched; fall rate is already a per-density metric the evaluator emits, so tracking it is not a pipeline change — OK.
  5. Training-data scale: same δ=0.04 DAgger query budget, no 10× scale-up — OK.
  6. Core MLP (512,256,128): explicitly untouched, no aux module added (kkanbu: "no architecture change … core MLP untouched, no aux module") — OK.
  7. Env = Go1NavigationForestEnvV5: unchanged — OK.
  8. No curriculum: the relabel is a per-STATE function of inverse-TTC applied uniformly at fixed δ=0.04 across ALL training steps; κ is a fixed constant per run (swept across runs), no density ramp, no within-run schedule of the training distribution — OK.
  - Tuning negation (no new losses / paradigms / architecture): kkanbu turn-1 verbatim — "no new loss (identical BC objective), no new paradigm (still DAgger distillation), no architecture change … a deterministic scalar transform of the supervised target, which is squarely 'any other hyperparameter is fair.'" — OK.
- **Anchor reference**: `d07-B1 armA` (the current champion card_id, 87.28±0.56; bar = its composite, per §12.7 later-batch re-target). kkanbu, turn-1 verbatim: "composite should edge above the 87.28 bar." (Note: d11-B2 β_0.50 is a CI-overlapping TIE at 87.96±0.83, not a confirmed overthrow; a genuine new champion needs a 3-seed CI lower bound above ~87.84.)
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal + config + immutables justification); [iteration_2.md](iteration_2.md) (complete falsifier + precondition ruling).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — no card in d11 batch_1/batch_2 has `reopen_candidate: true`) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | BC-label relabel (single-scalar) | Clearance-gated (inverse-TTC) relabel of the teacher's commanded v_x BC target, single swept decel-cap fraction κ∈{1.0,0.85,0.7,0.55}, decel-capped to the frozen loco budget, fall-rate-guarded; preceded by a recorded teacher-vs-student v_x-vs-TTC probe; re-targets champion d07-B1 armA (87.28). | filled |
