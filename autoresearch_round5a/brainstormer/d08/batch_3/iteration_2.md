# Iteration 2 — Stream `d08`, Batch 3

## Prompt to kkanbu
> Your previous answer was cut off mid-sentence (during "concrete config", at the checkpoint-selection clause). I have your decision (third aux variant: invariance-on-far-density PLUS an explicit sensitivity term on the near-field clearance→command gain; 3 arms {no-aux / invariance-only / invariance+sensitivity} vs the d07 DAgger reference; closed-loop rollout selection + clearance→command Jacobian as mechanism read, never a representation-axis metric).
>
> Please COMPLETE the remaining schema fields only (do not restate what you already gave):
> - concrete config: finish the checkpoint-selection sentence and add anything left (e.g. how the sensitivity term is weighted vs the invariance term, whether the sensitivity term is a loss added above the frozen core or a positive/negative construction, and confirm it stays an auxiliary module — no gradients into the core widths or locomotion).
> - expected outcome: which metric should move, by how much vs d08's own no-aux baseline (~83.5) and/or the d07 champion line (~92.43), and why.
> - expected_falsification: TWO-SIDED per stream convention — state hypothesis H about stream d08 and the condition under which it is FALSIFIED, including BOTH a positive-gain condition (OOD-dense composite vs no-aux) AND a mechanism-intact condition (the clearance→command Jacobian / braking-law reflex must survive).
> - anchor_reference: confirm null for this d08 slot.
>
> Reminder of the immutables you must respect (do not vary any): LIDAR only; locomotion frozen; env fundamentals fixed; eval pipeline fixed (six-density sweep, fixed composite weighting); training-data scale ~10k canonical v5_clean; core MLP (512,256,128) immutable (auxiliary modules free); env = Go1NavigationForestEnvV5; no curriculum (train δ=0.04 fixed throughout; optimization-side schedules are not curriculum).

## kkanbu response
> concrete config — finishing the checkpoint-selection clause: checkpoint selection stays on closed-loop rollout over the six-density sweep with the fixed composite weighting (OOD-dense heavily weighted), never on any validation-loss proxy or representation-axis metric — the metric I select on is the same one I ultimately test on, so I'm not letting a surrogate sneak in. On the weighting: the sensitivity term is a strictly auxiliary loss added ABOVE the frozen core — it reads the clearance→command Jacobian in the near-field band and penalizes desensitization there (a positive construction: we want gain preserved/sharpened where clearance collapses, not a term that pushes it toward zero), while the invariance term acts on far-density features. I keep the sensitivity weight subordinate to the invariance term — invariance is the primary hypothesis, sensitivity is the near-field guard rail — so I'd start it small enough that it cannot dominate the far-field objective, and tune only that one knob. Confirmed: no gradients into the core (512,256,128) widths and none into the frozen locomotion. Auxiliary modules are free; everything immutable stays immutable.
>
> expected outcome — the metric I expect to move is the OOD-dense composite. Against d08's own no-aux baseline (~83.5) I expect a real lift; against the d07 DAgger champion line (~92.43) I do NOT expect to fully close the gap with an aux term alone, and I'm honest that I'd be surprised if I matched it. The reason invariance-only might under-deliver here is that far-density invariance can wash out exactly the near-field clearance→command reflex that keeps you alive in the densest regime; the sensitivity term exists to stop that trade, so the story I'm testing is: invariance+sensitivity > invariance-only > no-aux on the dense tail, with the mechanism read explaining WHY.
>
> expected_falsification (two-sided) — H(d08): adding the near-field sensitivity term on top of far-density invariance yields both (a) a positive OOD-dense composite gain over no-aux, AND (b) a braking-law reflex that survives, readable as a preserved/non-degraded clearance→command Jacobian in the low-clearance band. H is FALSIFIED if EITHER side fails: falsified on the positive-gain side if invariance+sensitivity does not beat the no-aux baseline on the OOD-dense composite (a null/tie or regression); falsified on the mechanism-intact side if the clearance→command Jacobian / braking reflex is flattened, inverted, or otherwise destroyed even where the composite happens to move — because a score I can't explain mechanistically isn't a real result to me, and a gain bought at the cost of the reflex is not the invariant competence I'm after.
>
> anchor_reference — null for this d08 slot, confirmed.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
- Immutables self-check: all 8 §5 immutables PASS (see report.md for per-item positive evidence); kkanbu confirmed no gradients into core widths or frozen locomotion, aux modules only, train δ=0.04 fixed on canonical v5_clean, eval pipeline unchanged.
