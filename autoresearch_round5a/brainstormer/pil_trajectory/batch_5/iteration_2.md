# Iteration 2 — Stream `pil_trajectory`, Batch 5

## Prompt to kkanbu (verbatim)
> Your previous answer was cut off at "Expected outc...". Please continue and complete ONLY the remaining fields (do not repeat category/motivation/config, which you already gave):
>
> - expected outcome: which metric should move, by how much vs this stream's own bar (B3 nudge baseline 78.48 composite; own-stream anchor 63.39), and why. Be specific about the dense tier (d0.12/d0.16) and what each arm (A0 control, A1 relabel, A2 diagnostic reroute) is expected to do.
> - expected_falsification: one sentence in the form 'Hypothesis H about stream pil_trajectory is FALSIFIED if metric M does not move by Δ'. Make it two-sided / pre-registered on frac_sensed_but_committed if you think that best.
> - anchor_reference: confirm null (paradigm stream policy).
> - Explicitly confirm the three framing constraints: (i) the clearance-relabel is a DERIVED target from canonical data — legal under §5 immutable #5 (no new data collection); (ii) it changes the TARGET and keeps the BC/MSE objective — NOT a new loss term; (iii) the inference-time velocity-aware reroute (arm A2) is a DIAGNOSTIC-CEILING upper-bound only, separated from the shippable relabel deliverable (A1 on the immutable eval path).

## kkanbu response (verbatim)

Expected outcome: the metric I care about is out-of-distribution composite on the dense tier — d0.12 and d0.16 are exactly where trained-single-density competence should either hold or break, so that's my real test, not the in-distribution range. Against this stream's own anchor of 63.39, I expect A1 (relabel) to move the dense-tier composite meaningfully upward — my working target is to close a good fraction of the gap toward the B3 nudge baseline of 78.48, call it a several-point nudge over own-stream anchor, concentrated in d0.16 where the sensed-but-not-committed failures bite hardest. A0 (control) is the no-relabel single-density baseline and should stay flat at anchor — it exists precisely to strip the 'it just saw enough variety' explanation, so any dense-tier lift over A0 must come from the relabeled target inducing the invariant, not from incidental exposure. A2 (diagnostic reroute) is the inference-time velocity-aware upper bound: it tells me the ceiling of what's recoverable at test time, so if A1 gets close to A2 on the dense tier I know the relabel is doing the mechanistic work; a large A2–A1 gap tells me the competence isn't in the policy yet. What matters to me isn't just that the number moves — it's that I can explain the movement in terms of frac_sensed_but_committed, otherwise it isn't a real result.

expected_falsification: Hypothesis H — that the clearance-relabel target induces the sensed-then-committed invariant on stream pil_trajectory — is FALSIFIED if frac_sensed_but_committed on the dense tier (d0.12/d0.16) does not move by at least Δ above A0 in the A1 arm (and symmetrically, is falsified as a genuine training-side effect if it moves in A1 without A2 confirming an accessible ceiling), pre-registered two-sided.

anchor_reference: null — confirmed, per paradigm stream policy.

Framing constraints, confirmed: (i) yes — the clearance-relabel is a DERIVED target computed from the canonical data, no new collection, legal under §5 immutable #5; this is exactly the kind of lever I want, changing how the same data is used rather than buying coverage. (ii) yes — it changes the TARGET only, the objective stays BC/MSE, no new loss term; the whole point is testing whether the training method induces the circuit, not adding machinery. (iii) yes — A2, the inference-time velocity-aware reroute, is a DIAGNOSTIC-CEILING upper bound only, held strictly separate from the shippable deliverable, which is A1 on the immutable eval path.

(Graph-level confidence 0.857; llm_confidence 0.6; flagged=false. kkanbu's uncertainty note: methodology strongly graph-supported — single-density training, OOD-weighted dense-tier eval, mechanistic-over-benchmark values, control arms to strip incidental-exposure, derived-not-collected data preference — but the specific protocol numbers/thresholds are external framework detail, so it mapped known values onto the requested structure rather than recalling pre-registered Δ.)

## Immutables self-check (brainstormer, on the shippable A1 arm; A2 is diagnostic-only)
- 1 LIDAR only: relabel target derived from the 64-beam ring; head input unchanged (ring + core plan); no camera/depth — OK.
- 2 Locomotion frozen: head-only training; joint controller untouched — OK.
- 3 Env fundamentals fixed: trains at δ=0.04, 30×30 room, obstacle-gen unchanged — OK.
- 4 Eval pipeline fixed: A1 deliverable scored on the immutable six-density sweep; A2 reroute explicitly held OUT of the deliverable composite (diagnostic upper-bound, touches pure-pursuit path) — OK.
- 5 Training-data scale fixed: relabel is a deterministic geometric function of the existing v5_clean_trajectory demos; no new collection, no 10× — OK.
- 6 Core MLP immutable: (512,256,128) frozen; only the auxiliary nudge head's TARGET changes — OK.
- 7 Env = V5: yes — OK.
- 8 No curriculum: single fixed δ=0.04, no density schedule across training steps; A2's clearance-regulated reroute is inference-time only, not a training-distribution change — OK.
All 8 clear. kkanbu confirmed framing constraints (i)–(iii) verbatim above.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none for this stream)
- Extra context kkanbu requested: none
