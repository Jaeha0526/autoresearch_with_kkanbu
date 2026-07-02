# Summary so far — Stream `d08` (totally-new, anchorless), Batch 3

## Stream state (re-derived from cards, not hardcoded)

d08 is the anchorless paradigm-discovery stream: `anchor_reference=null`, so the
bar is the **card's own `expected_falsification` clause**, NOT a composite anchor
(per §2e d08/d09 path). No anchor JSON exists under `state/anchors/` for d08
(confirmed: only the 5 paradigm streams have anchors). The benchmark for batch-3
is therefore the **batch-2 result and its mechanism**, read from
`experiment_cards/d08/batch_2/B2.json` parts 5–7.

**Arc to date:**
- **B1 (set-pool, density-INVARIANT max+mean pooling): FALSIFIED.** Pooling
  collapsed the 64-beam angular profile into a free-space-dominated descriptor →
  policy count-blind, forward-speed nearly LIDAR-blind → could neither thread gaps
  nor add caution → collision-dominated, monotone-in-density OOD failure.
  OOD retention **R = 0.611** (R = mean(succ@{0.08,0.12,0.16}) / succ@0.04).
- **B2 (attention-over-beams, density-EQUIVARIANT, per-beam tokens, no pooling):
  CONFIRMED at 3 seeds.** R = **0.821 ± 0.061** (per-seed 0.774 / 0.793 / 0.897,
  all clear the +10pp-over-B1 bar of 0.711). Composite 72.33 ± 10.58 (ID-base-rate
  seed-noisy; R shape is stable). First 3-seed-confirmed positive of the round.

**Dominant mechanism (B2 part 6/7), load-bearing for batch-3 design:**
The win is **NOT speed-caution** — vx stays pinned ~0.75 across clutter for every
seed, identical to B1 (expert demos are near-constant-speed, BC saturates vx). The
win is **angular-resolution-preserved, proximity-scaled YAW STEERING** off the
unpooled 64-beam profile: LIDAR→yaw Jacobian is 4–5× LIDAR→vx, rising 69–292× as
obstacles approach. **Crucially, the load-bearing property is the PRESERVED
PER-BEAM ANGULAR STRUCTURE handed unpooled to the core — NOT the attention
weighting itself**: attention polarity was seed-interchangeable (seed_2 attends to
near/occupied beams, seeds 1&3 to far/free beams; both generalize equally). B2
part-6 Q3 and part-7 gap-(3) explicitly name the next test: *is self-attention
even necessary, or would a simpler non-pooled per-beam encoder suffice?*

## Batch-3 design target (from B2 part-7 recommendation)

Single-variable **NECESSITY ABLATION** (§5-clean): hold data (h1_clean.hdf5, k=1,
69D) / vehicle (PIL-control velocity BC) / core MLP (512,256,128, immutable §5,
§12.8) identical; swap the B2 attention head for a non-attention, non-pooling,
angular-structure-PRESERVING LIDAR encoder. Candidate encoders to inform from
literature:
1. **Per-beam shared MLP, NO pooling** (each of 64 beams → shared small MLP → 64
   features concatenated unpooled into the core).
2. **Circular / 1D CNN on the ring** (shift-equivariant, beam 63↔0 wraparound;
   §12.8 names circular CNN as the ring-equivariant family member).
3. **Lightweight non-attention set-to-sequence** preserving beam order.
Falsifiable question: does a simpler structure-preserving encoder match B2
R≈0.82 (→ attention NOT necessary, structure-preservation is the mechanism), or
fall back toward B1 R=0.611 (→ attention itself is load-bearing)?

Secondary (lower priority): the ID seed-variance is an outlier goal→yaw
steering-gain (open-space wander), invisible to val-loss → a closed-loop
checkpoint-selection / goal-branch-gain regularization lever.

## Relevant prior websearch findings (batch 1–2)
- §12.8 circular-conv family already sourced: CCTNet (arXiv 2405.10793),
  circular-symmetric correlation layer (Springer 2022) — single-column conv
  ignores beam 63↔0; circular conv respects it.
- Capacity guardrail (arXiv 2102.02127): "more powerful encoder ≠ better OOD nav"
  — target OOD-relative R, not expressiveness. Directly relevant: a SIMPLER
  encoder matching attention would be a *positive* under this guardrail.
- LiCS (arXiv 2406.14947): transformer-BC on cluttered LiDAR — the attention
  reference template.

## Known open questions for batch-3
- Is there field evidence that a **non-attention** order/structure-preserving
  encoder (1D circular conv, per-beam MLP, MLP-Mixer-style token mixing) matches
  attention for cluttered LiDAR control? (necessity ablation)
- What is the right minimal circular-CNN design for a 64-beam 1D ring (kernel
  size, padding=circular)?
- For the secondary lever: field methods for **closed-loop checkpoint selection**
  in BC when validation MSE fails to predict closed-loop return (compounding
  error), and goal-branch / steering-gain regularization.
