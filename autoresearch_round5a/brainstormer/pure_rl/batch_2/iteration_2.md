# Iteration 2 — Stream `pure_rl`, Batch 2

(Neutral continuation: iteration-1's response was truncated by the 1024-token cap. This turn only asks kkanbu to COMPLETE the truncated `expected outcome` + supply the `expected_falsification` clause. No new framing, no leading hint, no revision request.)

## Prompt to kkanbu
(verbatim; learn=False, same session_id ec62edac-5aba-4911-86a0-9dccb4cd6377)

Your previous answer was cut off mid-sentence at "the whole point of the cone gate is to break the as...". Please COMPLETE the proposal — pick up where it stopped. I need, verbatim and complete:
- the rest of **expected outcome** (which density bands move, by how much vs the stream's own anchor 83.0, and the low-band delta0.01-0.08 expectation), and
- the **expected_falsification** sentence in the form "Hypothesis H about stream `pure_rl` is FALSIFIED if metric M does not move by delta" — incorporating the two-sided clause (delta0.16 >= +4pp WITHOUT delta0.12 giveback AND no delta0.01-0.08 regression) AND the explicit fall-rate guard (since the giveback hides in falls, not collisions).
Do not restate the category / motivation / concrete config you already gave unless you wish to revise them.

## kkanbu response
(verbatim)

**expected outcome (continued):** ...the whole point of the cone gate is to break the assumption that closing-speed itself is the problem — it isn't, the *uncorrected approach into a real conflict* is. So the band I expect to move is δ=0.16, where B1 measured collisions carrying positive mean vx (+0.094) — driving forward at minimum clearance. With a C3BF-style closing-velocity-direction gate that fires only when the approach vector points into the cone, and decel capped to the loco controller's absorbable budget, I expect δ=0.16 success to lift roughly +4 to +6pp over the stream's own anchor 83.0 (anchored on the per-density B0 profile 100/100/96/87/69/73). δ=0.12 should hold flat — the gate must NOT slide the competence window the way B1's entropy bump did (δ0.12 +10 / δ0.16 −6, net-cancelled by the 2.5 vs 2.0 weights). Crucially, the low bands δ=0.01–0.08 should be essentially untouched (within ±1pp): by construction C3BF gives zero intervention (u*=0) when the margin holds, so the gate does not fire in open field or low clutter — that's the structural protection against the d10-B2 mirror-image over-braking trap. δ=0.02/0.04/0.08 stay at ~100/96/87. The net composite gain is modest precisely because only the heaviest-weighted OOD band moves, but it's a *genuine per-density lift*, not a window-slide — and that's the result I actually care about.

**expected_falsification:** Hypothesis H — that a closing-velocity-direction (collision-cone) gated braking-commitment term with decel capped to the loco controller's absorbable budget produces a genuine density-invariant lift at the OOD tail — about stream `pure_rl` is FALSIFIED if metric M (per-density success) does not move such that δ=0.16 rises ≥+4pp WITHOUT a δ=0.12 giveback AND with no regression at the low-density bands δ=0.01–0.08, where 'no giveback' must be checked on the fall rate, not collisions alone — i.e. the lift is also FALSIFIED if δ=0.16 (or any δ≥0.08) fall rate rises above the B0/B1 baseline, since d10-B2 taught me the giveback hides in tip-over falls rather than collisions.

(graph confidence 0.628; llm_confidence 0.70/0.78)

## Status
- Slot covered: yes (config from iter 1 + expected outcome + falsification from iter 2 = complete)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
