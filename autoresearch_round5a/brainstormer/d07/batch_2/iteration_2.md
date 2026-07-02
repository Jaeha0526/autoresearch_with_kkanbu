# Iteration 2 — Stream `d07`, Batch 2

## Prompt to kkanbu (continuation — same session_id dfb3bd1c-673e-42cb-83b1-0a35091a77e1, learn=False)
(verbatim)

Your turn-1 answer was cut off by an output-length limit right at "(iv)". Please continue and COMPLETE the proposal from where it stopped. Do not revise (i)-(iii) — just finish:

(iv) the optional SECONDARY corroborating diagnostics (the efficiency signature 2309.02390, and the cheap internal-state probe 2506.21551) — and confirm they are corroborating only, never the falsifier.

Then the three remaining required fields:

- **expected outcome**: which metric should move, by how much, vs what baseline (the in-family arm's own success on the held-out family), and why.

- **expected_falsification**: one sentence of the form "Hypothesis H about stream d07 is FALSIFIED if metric M does not move by Delta". Sharpen the exact clause that distinguishes genuine-invariance (the holdout-trained arm's success on the held-out family does NOT drop substantially vs the in-family-trained arm's success on that same held-out family) from memorized-union (it DOES drop). State the density bands (the delta0.12/0.16 OOD tail) and the Delta threshold (a concrete pp number or composite-point number, and across how many seeds with what CI rule).

- **anchor_reference**: a list of 1-2 paradigm stream names per ADR 0009 (non-provisional, non-abandoned). Available: pure_rl 87.5, privileged_rl 85.83, offline_rl, pil_control, pil_trajectory.

## kkanbu response (turn 2 — verbatim)

(iv) Secondary corroborating diagnostics. I'll carry two cheap signals alongside the per-density success metric, but I want to be explicit that they are corroborating only and never the falsifier. The efficiency signature (2309.02390) — sample/skill-acquisition efficiency, how few demos/updates it takes the invariance-head arm to reach its OOD-tail competence — corroborates the Chollet framing that real generalization, not coverage, is doing the work; if invariance is genuine, the head arm should reach the tail more efficiently than the coverage-matched control. And the cheap internal-state probe (2506.21551) — a linear readout on the core MLP's hidden activations testing whether training-density is decodable — corroborates the mechanism: if features are density-invariant by construction, density should become HARDER to decode in the head arm than the control. Both are mechanism evidence that helps me explain WHY any gain appears, which is what I actually care about — a score I can't explain mechanistically isn't a real result to me. But neither can FALSIFY the hypothesis. The falsifier lives entirely in the per-density held-out success metric below; the probe and the efficiency curve only tell me whether the story is coherent, never whether the hypothesis stands or falls.

**expected outcome**: The metric that should move is the holdout-trained arm's success on the held-out family at the δ0.12/0.16 OOD tail. The right baseline is the in-family-trained arm's OWN success on that same held-out family — that's the genuine-invariance bar. Genuine invariance means the holdout-trained arm closes most of the gap: I expect its δ0.16 success to land within ~4pp of the in-family arm's δ0.16 success on that family (vs the privileged_rl cliff, where δ0.16 collapses to ~64%), with the coverage-matched control NOT closing that gap. The point of the design is the contrast, not the absolute number.

**expected_falsification**: "The density-invariance hypothesis about stream d07 is FALSIFIED if, at the δ0.12/0.16 OOD tail, the holdout-trained arm's success on the held-out family DROPS by more than Δ=4pp (composite-point) relative to the in-family-trained arm's success on that same held-out family — i.e. the gap behaves like memorized-union (substantial drop) rather than genuine-invariance (no substantial drop) — across 3 seeds, requiring the 95% CI on the per-arm difference to exclude zero." The sharpening clause is exactly this: invariance is confirmed only when the holdout-trained arm does NOT drop substantially vs the in-family arm on the held-out family AND the coverage-matched control DOES drop; if both drop, it's memorized union; if the head arm closes the gap but the coverage control closes it too, the gain is coverage, not invariance — that's the one distinction I refuse to let myself rationalize away.

**anchor_reference**: [privileged_rl, pil_control] — privileged_rl (85.83) is the teacher's paradigm and the sharp-cliff case the hybrid directly targets, so it sets the relevant bar; pil_control (78.72) as the second LIDAR-only distillation reference.

## Immutables self-check (run on the completed config, per section 4.5 — positive evidence)
1. LIDAR only: both arms are raw 64-beam LIDAR students; no depth/camera/RGB added — OK.
2. Locomotion frozen: DAgger distills the privileged_rl-B0 teacher into the student core; loco checkpoint untouched, no gradients into it — OK.
3. Env fundamentals fixed: 30x30 m room, 0.3 m circular Poisson obstacles unchanged; the motif split only SELECTS which generated delta=0.04 scenes the DAgger buffer samples, not the generation logic or physics — OK.
4. Eval pipeline fixed: both arms run the full six-density sweep with fixed composite weighting; held-out-family success is a post-hoc stratification of those eval episodes, only target density varies — OK.
5. Training-data scale fixed: identical query budget / buffer size across arms (~10k-scale); no 10x scale-up — OK.
6. Core MLP (512,256,128) immutable: both arms use the immutable core; the dead APRL head is dropped, no new module added — OK.
7. Env = Go1NavigationForestEnvV5: explicitly the V5 forest, not V3/new variant — OK.
8. No curriculum: density fixed at delta=0.04 throughout training for BOTH arms; the holdout is a STATIC scene-construction split (holdout arm never samples the held-out arrangement at any step) at fixed delta=0.04 — not a density/goal/reward schedule that varies across training steps. Differing-but-fixed train distributions between arms is the diagnostic axis, not a within-run curriculum — OK.
=> All 8 clear with positive evidence. No violation flag; loop breaks.

## Status
- Slot covered: yes (category + motivation + concrete config (i)-(iv) + expected outcome + expected_falsification + anchor_reference all delivered)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in stream)
- Extra context kkanbu requested: none
- Note (faithful record, neutral): kkanbu's verbatim (iv)/trailing-clause occasionally uses the B1 carry-over vocabulary "head arm" / "coverage-matched control"; in the B2 design the two arms are the in-family-trained arm and the holdout-trained arm (both raw-LIDAR, no head). The OPERATIVE falsifier is the main quoted sentence (holdout-trained vs in-family-trained arm success on the held-out family at delta0.12/0.16, Delta=4pp, 3 seeds, 95% CI on the per-arm difference excludes zero), which uses the correct B2 terms.
