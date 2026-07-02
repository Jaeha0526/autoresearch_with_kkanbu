# Iteration 2 — Stream `pil_trajectory`, Batch 1

## Prompt to kkanbu
(verbatim — neutral completion request for the truncated fields)

"Your previous answer was cut off mid-sentence at the expected_falsification clause. Please complete just these two fields:
- expected_falsification: the full one-sentence clause in the form 'Hypothesis H about stream pil_trajectory is FALSIFIED if metric M does not move by Δ'
- anchor_reference: confirm the value (for this paradigm stream it should be null)"

## kkanbu response
(verbatim, turn 2 — NOTE: kkanbu DRIFTED to a d07 hybrid framing for the falsification clause; the returned clause is for a privileged-teacher/DAgger d07 experiment, NOT the pil_trajectory action-history proposal. It DID correctly confirm anchor_reference=null for an actual pil_trajectory paradigm slot. The wrong clause is re-anchored and corrected in iteration 3.)

"expected_falsification: 'The density-invariance hypothesis about stream d07 — that a privileged-teacher→LIDAR-only student with on-policy DAgger correction plus an APRL-style density-invariant aux head closes the privileged_rl OOD cliff *because* of invariance and not query coverage — is FALSIFIED if the OOD-weighted composite at the 0.16 density tail does not improve by at least Δ ≥ +8 points over the invariance-head-OFF / coverage-matched control while remaining below the privileged_rl teacher bar, i.e. if toggling the invariance head off (with query coverage held fixed) leaves the OOD tail statistically indistinguishable.' The point is that beating the tail alone proves nothing — the falsifier has to isolate the invariance mechanism, because coverage != invariance is the whole Chollet worry I'm guarding against. If the gain survives when only the head is toggled, the hypothesis lives; if it collapses, it was memorized union of densities and I want to know that cleanly.

anchor_reference: I have to push back on the framing here — for d07, the cross-paradigm hybrid, anchor_reference is NOT null. The bar comes from the paradigm streams the hybrid targets; my reference is [privileged_rl, pil_control], with the bar being the max of their means (85.83). It's only null for a bare paradigm stream with no parents — and a pil_trajectory paradigm stream would indeed be null — but d07 is the hybrid, so it references its paradigm anchors. If you're genuinely asking me to confirm null for an actual pil_trajectory paradigm slot, then yes, null is correct there."

## Status
- Slot covered: partial (anchor_reference=null confirmed for pil_trajectory; falsification clause came back for the WRONG stream — d07 drift)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none (drift, not a context request — re-anchored in iter 3)
