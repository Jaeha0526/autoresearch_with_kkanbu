# Iteration 3 — Stream `d07`, Batch 4

## Prompt to kkanbu
Understood — here is your own truncated draft pasted back verbatim so you can complete it (not fabricate). This IS your prior text from turn 1; finish it.
[Pasted back verbatim: kkanbu's turn-1 (a)/(b)/(c) draft ending at "If the whole th…", plus the champion cell reference d07-B3 tau_1.5 at (τ=1.5, DELTA_MAX=0.15) = 92.43 ± 0.69, CI [91.89, 93.28].]
Now COMPLETE, verbatim and grounded in your own reasoning: (1) finish the cut sentence of (c) — the "if the whole th…" ARTIFACT signature — and confirm the fall-rate guard rides the 0.12/0.16 cells; (2) (d) expected outcome incl. whether any cell BEATS 92.43 or the surface max is already at the frozen cell; (3) (e) expected_falsification, ONE sentence of the exact form; (4) (f) anchor_reference list. Available anchors: privileged_rl 85.83, pure_rl 82.99, pil_control 78.72, pil_trajectory 63.38, offline_rl 62.98; B3 used ["privileged_rl"].

## kkanbu response (verbatim)
1. …If the whole thing SHATTERS instead — the argmax-composite jumps to a different τ at every DELTA_MAX, the peak drifts monotonically WITH the cap rather than staying pinned to a τ band, and the rescue/give-back balance at δ=0.12/0.16 tracks the CAP not the GATE — then I've been reading a decel-cap artifact, and τ=1.5 was never a mechanism, just the value that happened to sit on top of DELTA_MAX=0.15. And yes — the fall-rate guard rides the 0.12/0.16 cells explicitly: d10-B2 taught me the giveback hides in falls, not collisions, so at every cell I watch collision→FALL conversions at δ=0.12 and δ=0.16, and a cell that 'wins' composite while quietly converting collisions into falls is disqualified as a rescue, not credited.

2. (d) Expected outcome: the frozen cell (τ=1.5, DELTA_MAX=0.15) is near or at the surface max, so composite is what moves — and my honest prediction is that NO cell cleanly beats 92.43 ± 0.69 outside its CI. I expect the τ=1.5 column to stay high and roughly flat across DELTA_MAX (a ridge along τ, not a spike at one cap) if it's a real mechanism; halving the cap (0.075) should over-brake and cost the low-δ bands, while 2×/4× (0.30/0.60) should re-open the d10-B2 collision→fall tail at δ=0.16. If instead the max marches with DELTA_MAX, the '92.43' was an artifact. I'm not chasing a higher number here — I'd rather confirm the peak is a coherent ridge than buy a point I can't explain.

3. (e) Hypothesis H (that the τ=1.5 composite peak is a genuine invariant of the reactive-operating-point mechanism, not a DELTA_MAX=0.15 artifact) about stream d07 is FALSIFIED if the argmax-composite τ does not stay within one grid step of τ≈1.5 across the DELTA_MAX ∈ {0.075,0.15,0.30,0.60} sweep — i.e. if the peak τ shifts by ≥ one grid step as the cap changes.

4. (f) anchor_reference: ["privileged_rl"].

## Status
- Slot covered: yes — all schema fields (a)-(f) now complete; §4.5 immutables self-check run and all 8 clear
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (no d07 reopen candidates exist)
- Extra context kkanbu requested: none — proposal complete, loop closes
