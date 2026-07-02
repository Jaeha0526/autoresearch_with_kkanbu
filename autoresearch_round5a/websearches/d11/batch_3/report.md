# Websearch Report — Stream `d11`, Batch 3

**Stream**: d11
**Batch**: 3
**Total iterations**: 1
**Total WebSearch calls**: 0
**Total WebFetch calls**: 0
**Cap hit**: no
**kkanbu unreachable events**: 0

## Conversation trace with kkanbu

### Turn 1 — ENOUGH (no search requested)
**kkanbu asked for**: nothing — it opened with the `ENOUGH` token on the first turn.

**Why ENOUGH** (verbatim recorded in [iteration_1.md](iteration_1.md)): kkanbu judged the
field context already sufficient to design the d11-B3 slot. Its reasoning: the lever is
clear (brake-for-clearance on v_x); the failure mode is kinematically proven brake-avoidable
(d11-B2); d10-B2 already supplies the falsifier-shaped guardrails (gate on inverse-TTC /
rate-of-range-closure, cap commanded deceleration to the loco layer's absorbable budget,
make it population-selective); and the just-falsified β-mixing tells it that re-weighting
*which* states get labels is a dead axis — so the move must be in **label-value space, not
label-coverage space**. The remaining uncertainty is sub-question (c) — *is the fast-driving
blind spot inherited from the teacher or manufactured by distillation* — which it explicitly
flagged as an **on-rollout probe, not a websearch question** (measure the teacher's own
v_x-vs-TTC curve at δ=0.16 against the student's).

**Search resolution**: none — no terms to resolve. Loop terminated cleanly at turn 1 per
§3.2 step 3 (ENOUGH). Total WebSearch=0, WebFetch=0.

## Citations summary
No new sources were fetched this batch (ENOUGH on turn 1, no searches run). Field anchors
carried forward from prior d11 batches remain available to the brainstormer in
`websearches/d11/batch_2/report.md` (TRANSIC online-correction relabeling; Thinking Machines
"On-Policy Distillation"; REASAN / REBot reactive safe-navigation for legged robots; DAgger
canonical / Ross et al.; DART / Laskey et al. as the rejected coverage-broadening confound).

## Dead ends
None this batch — no searches were issued. (The "literature" axis itself was the implicit
dead end: kkanbu's position is that the open question is now a mechanism-discrimination
probe on saved rollouts, not a field-context gap. Recorded so the brainstormer doesn't
re-spawn a search expecting a paper hit for a question that is internal to this project's
teacher/student rollouts.)

## For the brainstormer
- **Committed lever (label-value, not label-coverage)**: a **clearance-gated relabel of the
  privileged teacher's commanded forward speed (v_x)** — short-range **inverse-TTC**
  (TTC = closest-beam-range / closing-speed) scales the supervised v_x target *down* toward a
  value the frozen loco layer can absorb, then train as **standard DAgger BC, no new loss**.
  This stays inside the d11 tuning negation (§5 / §12.7): it touches the *label*, not the
  loss, paradigm, or architecture. This is the next move OVER another magnitude/mixing sweep.
- **Inherit d10-B2's guardrails (sibling-stream evidence, not a paper)**: the BLUNT version
  (global closing-speed reward penalty on PPO) FAILED — δ=0.16 dropped −2pp because hard
  deceleration **converted collisions into FALLS** (frozen loco can't absorb abrupt braking).
  So the relabel MUST be **deceleration-capped** (a softened target, not a hard stop) and
  **gated on inverse-TTC / rate-of-range-closure**, not raw closing-speed-at-short-range.
- **Resolve the load-bearing prior FIRST (kkanbu's stated gate, sub-question c)**: probe the
  **teacher's own v_x-vs-TTC curve at δ=0.16 vs the student's** on saved rollouts. If the
  teacher already brakes and the student fails to copy → relabel is the WRONG fix (it's a
  distillation-fidelity failure). If the teacher also charges in (privileged obs let it
  trust it can thread the gap) → blind spot is INHERITED and relabeling is exactly right.
  kkanbu said it "won't propose the relabel until I've measured" this — surface it to the
  mechanism-analyzer / starter as a precondition.
- **On "do clearance-teaching + speed-control ADD" (sub-question b)**: kkanbu's instinct is
  they are **REDUNDANT if both gate on the same TTC signal** — a single clearance-gated speed
  relabel IS the speed-control lever. Resist stacking two components until an ablation forces
  it; default to the single-knob (clearance-gated v_x relabel scalar) for attributability.
- **Two-sided falsifier (carry into the card, from d11-B2 part 7)**: a genuine fix lifts
  δ=0.16 by ≥+4pp WITHOUT giving back δ=0.12 AND with no regression at δ0.01–0.08. The lever
  is **action-dependent (v_x IS the action) → NOT Ng-1999 policy-invariant**; the "genuine
  fix" verdict rests entirely on the per-density two-sided falsifier, not any borrowed
  invariance proof. Watch the mirror-image over-braking trap (buying δ=0.16 by globally
  slowing down).
- **Methodology carry-overs**: re-target champion **d07-B1 armA (87.28 ± 0.56)**; any claim
  within that CI is seed noise. 3-seed before any sub-2pp claim. Check the EMA best_step=0 →
  fallback-to-latest checkpoint pathology per seed (burned d11-B1; structurally precluded but
  verify).
