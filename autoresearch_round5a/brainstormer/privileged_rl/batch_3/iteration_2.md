# Iteration 2 — Stream `privileged_rl`, Batch 3

## Prompt to kkanbu (neutral completion request)
Your previous answer was cut off mid-sentence at "expected outcome" (ending: "...should stay flat by construction (PBRS invariance + the relu-"). Please COMPLETE the proposal with exactly these three items, and nothing that changes the config you already gave:
1. expected outcome (finish it): complete the low-density-bands sentence and state the d0.12 expectation.
2. expected_falsification: give it as "Hypothesis H about stream privileged_rl is FALSIFIED if metric M does not move by Delta" and spell out all four conditions that must ALL hold (d0.16 >= +4pp via lower speed-at-contact; no d0.12 giveback; no d0.01-0.08 regression; no collisions-converted-to-falls), with the numeric bar and fall-rate guard.
3. anchor_reference: confirm the value (paradigm stream; B0/B1/B2 all null).
This is a neutral completion request -- do not change your category, potential form, swept axis (c_d in {0.5,0.8,1.64}), privileged channel, gate, or restore recipe.

## kkanbu response (verbatim)
**expected outcome (finished):** ...the low-density bands d0.01–0.08 should stay flat by construction (PBRS invariance + the relu-gate giving zero shaping whenever the closing-into-cone signal is inactive, so the term simply never fires in open field or at low clutter -- no force to regress those bands). The lift lives entirely in the OOD tail: d0.16 should rise by ~+4 to +6pp against the 85.83-ish paradigm level, driven by lower speed-at-contact converting would-be point-blank collisions into clean passes rather than into brakes-too-late crashes. For d0.12 my expectation is a wash -- flat, no meaningful move up or down; I explicitly do NOT want to buy d0.16 by sliding the competence window and handing back d0.12 the way B1's entropy lever did. A d0.12 giveback would tell me I've just shifted the window again, not induced the density-invariant braking-commitment circuit I'm actually after.

**expected_falsification:** Hypothesis H (that a cone-gated, decel-capped inverse-TTC braking-commitment term induces a genuine density-invariant lift in the OOD tail rather than another window-slide or an over-braking Pareto trade) about stream `privileged_rl` is FALSIFIED if metric M = per-density success does not move such that ALL FOUR of the following hold simultaneously: (1) d0.16 success rises >= +4pp versus the anchor AND the mechanism is lower measured speed-at-contact (not a global slowdown); (2) NO d0.12 giveback -- d0.12 does not fall more than ~1pp below anchor; (3) NO regression at the low-density bands d0.01–0.08 (each stays within ~1pp of anchor, the mirror-image/over-braking guard); and (4) NO collisions-converted-to-falls -- the d0.16 fall-rate does not rise above the anchor's fall-rate (the explicit fall-rate guard, since d10-B2 taught me the giveback hides in falls, not collisions). If any one of these four fails, the hypothesis is falsified.

**anchor_reference:** B0/B1/B2 all carried null because privileged_rl is a paradigm stream, and I keep that convention -- anchor_reference = null for B3. The numeric bar I hold myself to is the privileged_rl paradigm level (~85.83 composite, ~64% at d0.16), but the recorded anchor_reference field stays null, consistent with the stream's paradigm status.

## Status
- Slot covered: yes (proposal complete: category, motivation, config, swept axis, privileged channel, gate, expected outcome, 4-part falsification, anchor_reference)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
- Immutables self-check: PASS — all 8 §5 immutables respected (see report.md)
