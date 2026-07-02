# Summary so far — Stream `d08` (totally-new, anchorless), Batch 4 (FINAL)

## Stream state (re-derived from cards, not hardcoded)

d08 is the anchorless paradigm-discovery stream: `anchor_reference=null`, so the
bar is the **card's own `expected_falsification` clause**, NOT a composite anchor
(per §2e d08/d09 path). No anchor JSON exists under `state/anchors/` for d08
(confirmed: only the 5 paradigm streams have anchors). The benchmark for batch-4
is the **B2 win (R=0.821) and B1/B3 failure floor (R≈0.61)**, read from
`experiment_cards/d08/batch_{1,2,3}/*.json` parts 5–7. Primary metric is the
**high-density OOD retention ratio** R = mean(succ@{0.08,0.12,0.16}) / succ@0.04.

## The arc (B1 -> B2 -> B3), from the cards

- **B1 — density-INVARIANT max+mean set-pool (PointNet-style head): FALSIFIED, R=0.611.**
  Pooling collapsed the 64-beam angular profile into a free-space-dominated,
  count-blind descriptor; collision-dominant monotone OOD failure.
- **B2 — global self-ATTENTION over per-beam tokens (no pooling): CONFIRMED 3-seed, R=0.821 (+21pp).**
  Mechanism = angular-resolution-preserved, proximity-scaled YAW steering off the
  UNPOOLED global representation (LIDAR->yaw Jacobian rises 69-292x as obstacles
  approach; attention polarity itself is seed-interchangeable, so the load-bearing
  property is the global-and-angle-resolved per-beam representation, not the
  specific attention weights).
- **B3 — LOCAL circular-1D-CNN (single-variable swap vs B2): FALSIFIED, R=0.616** (collapsed
  to B1's floor). The 3-turn mechanism analysis PROVED this is
  global-attention-NECESSITY, not underfit: B3's per-beam channel has a strictly
  local receptive field (100% influence mass within +/-6 beams; RF spread 2.80 vs
  B2's 16.1), mathematically incapable of an all-beam representation. Its two LIDAR
  channels are {mean-pool = GLOBAL but angle-BLIND} U {per-beam profile =
  angle-RESOLVED but 100%-LOCAL} — NEITHER is "global AND angle-resolved." B2's
  attention uniquely supplies that intersection. In-dist-base confound disentangled
  and REFUTED (matched BC val floor; 100k inert training steps; dead steering map).

## The precise residual B3 opened (the batch-4 question)

The single-variable swap (B2->B3) changed BOTH globality AND the mixing mechanism
(global self-attention -> local convolution). So the arc pins "GLOBAL all-beam
mixing is necessary" but does NOT isolate "attention / content-based dynamic
weighting SPECIFICALLY" from "any operator with a GLOBAL beam receptive field."
B3 part-7 names the batch-4 direction precisely:

> A GLOBAL-receptive-field, NON-attention beam mixer that PRESERVES per-beam
> angular resolution — a "global AND angle-resolved" representation like B2 but
> WITHOUT content-based attention weights. Two-sided readout (gated on the new
> mixer's R): R~0.82 => mere GLOBALITY is the mechanism (attention sufficient, not
> necessary); R~0.61 => content-based query-key weighting is specifically
> load-bearing (attention is a necessary operator).

Required property of the new module (the free auxiliary; core MLP (512,256,128)
immutable per §5/§12.8): GLOBAL receptive field + ANGULAR-resolution-preserving +
NON-attention (no content-based dynamic weights). LIDAR-only 64-beam ring; BC
velocity vehicle; demos sliced from canonical bundle (k=1/69D, no re-collection);
train delta=0.04; eval immutable six-density sweep; d08 anchorless.

## Relevant prior websearch findings (batch 1-3) — already in hand

From `websearches/d08/batch_3/report.md` (do NOT re-search these):
- MLP-Mixer (2105.01601), RaftMLP "How Much Can Be Done Without Attention?"
  (2108.04384), circulant token-mixing MLP (2106.14882) — token-mixing MLP is a
  GLOBAL, content-INDEPENDENT mixer; vision results say "conv and attention both
  sufficient, neither necessary" with effect attributed to TOKEN EMBEDDING. Field
  analog of B3's "globality, not the operator" hypothesis — already cited.
- ACmix / Attentive Convolution (attention<->conv interchangeable); Schubert /
  CCTNet circular-padding (the beam-63<->0 seam fix); capacity guardrail
  (2102.02127: more expressive != better OOD).

## Known open questions for batch-4 (what to search NEW)

The B3 search already covered MLP-Mixer/RaftMLP/circular-conv. The UNCOVERED
candidate global-non-attention mixers from the task framing are:
1. Fourier / spectral token mixing (FNet) and Global Filter Networks (GFNet) —
   content-INDEPENDENT global mixing in the frequency domain; cleanest "global,
   definitely not attention" contrast. How much of attention's gain do they recover?
2. gMLP / Spatial Gating Unit ("Pay Attention to MLPs") — static global spatial
   projection; the canonical "is attention necessary?" ablation.
3. FiLM / global-pool-and-broadcast / squeeze-excitation — re-inject a global
   summary per beam while KEEPING the per-beam profile (global AND angle-resolved
   without attention). Design details for a 1D ring.
4. Dilated / full-ring circular CNN — global receptive field via dilation
   stacking; concrete dilation schedule to span 64 beams.
5. The discriminating evidence: does static global mixing generalize OOD as well
   as content-based attention, or is dynamic content-based weighting specifically
   what generalizes to unseen clutter densities?
