# Summary So Far — Brainstormer, Stream `d08`, Batch 3

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/d08/batch_3/report.md` (+ `summary_so_far.md`).
- **Attention is very likely NOT specifically necessary.** Vision results are explicit that attention and convolution are interchangeable (ACmix CVPR 2022; Attentive Convolution arXiv 2510.20092), and "neither convolution nor attention is necessary" when token structure is preserved — effectiveness is attributed to the TOKEN EMBEDDING (≈ B2's per-beam tokenization), not the mixing operator (MLP-Mixer 2105.01601; RaftMLP 2108.04384). This is the field analog of B2's seed-interchangeable attention polarity (report §"For the brainstormer", bullet 1).
- **Recommended ablation = a mixing-locality ladder**, since the field says the variable that matters is structure-preservation, not the operator: (i) per-beam shared MLP = ZERO cross-beam mixing; (ii) **circular 1D-CNN = LOCAL ring mixing** (beam 63<->0 wraparound, §12.8); (iii) B2 attention = GLOBAL mixing (reference) (report bullet 2).
- **Circular CNN is the lowest-risk non-attention arm**: 1-2 1D-conv layers -> immutable (512,256,128) core is a deployed real-time reactive-nav design (arXiv 2509.08095, 2102.08758); the ONLY project-specific requirement is CIRCULAR padding — standard zero-pad breaks shift-equivariance at the beam 63<->0 seam (Schubert 2019; CCTNet arXiv 2405.10793) (report bullet 3).
- **CRITICAL warning**: do NOT copy place-recognition rotation-INVARIANT designs (DeepRING 2210.11029, GMR-Conv) — their full-rotation-invariance objective would re-collapse angular structure into B1's count-blindness. Take ONLY the circular-padding mechanism; d08 wants EQUIVARIANCE, not invariance (report Dead ends + bullet 6). Capacity guardrail (arXiv 2102.02127): a SIMPLER encoder matching attention is the positive result we want — target OOD-relative R, not expressiveness.

## 2. Project conventions for this stream
Verbatim, program.md §12.8 (LIDAR architecture family):
- "**MLP** (flat 64-dim input): respects no LIDAR symmetries; baseline."
- "**Circular CNN**: shift-equivariant on the ring (beam 63 <-> beam 0)."
- "**PointNet** (set view): permutation-invariant; density-invariant by construction."
- "**Attention** (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather than structural invariance."
- "Specifying a non-default LIDAR architecture is an available design decision in any stream's slot proposal (assuming it doesn't violate the core-MLP immutability — auxiliary perception heads around the core are free)."

Note the family arc: B1 measured **PointNet**, B2 measured **Attention**; **Circular CNN** is the un-measured §12.8 member and the recommended batch-3 arm.

## 3. Within-stream prior cards (R5)
- **d08-B1** (`experiment_cards/d08/batch_1/B1.json`) — PointNet set-pool, density-INVARIANT. **Status: complete, FALSIFIED.** Max+mean pool collapsed the 64-beam angular profile into a free-space-dominated descriptor (61.6% of channels won by free beams) -> count-blind, forward-speed nearly LIDAR-blind (vx bit-invariant to 0->32 added obstacles) -> collision-dominated, monotone-in-density OOD failure. **R = 0.611** (single-seed-final, §12.6). Part 7 reframed the design target as density-EQUIVARIANCE. `reopen_candidate: false`.
- **d08-B2** (`experiment_cards/d08/batch_2/B2.json`) — attention-over-beams, per-beam tokens, no permutation pooling, density-EQUIVARIANT. **Status: complete, CONFIRMED at 3 seeds** (first 3-seed-confirmed positive of the round). **R = 0.821 +/- 0.061** (per-seed 0.774 / 0.793 / 0.897, all clear the 0.711 bar); composite 72.33 +/- 10.58 (ID-base-rate seed-noisy; R shape stable). `reopen_candidate: false`.
  - **B2 mechanism (parts 6-7, the design driver):** the OOD win is **NOT speed-caution** (vx pinned ~0.75 across clutter, every seed, identical to B1) and **NOT the attention weighting itself** (attention polarity seed-interchangeable: seed_2 attends near/occupied beams, seeds 1&3 far/free beams, all generalize). The win is **angular-resolution-preserved, PROXIMITY-SCALED YAW STEERING** off the unpooled 64-beam profile: LIDAR->yaw Jacobian 4-5x LIDAR->vx, rising 69-292x as obstacles close. **Load-bearing property = PRESERVED PER-BEAM ANGULAR STRUCTURE handed unpooled to the immutable core — not the attention operator.**
  - **B2 part-6 Q3 / part-7 gap-(3) explicitly name batch-3:** "the attention-polarity degeneracy suggests the per-beam structure, not the learned weighting, is load-bearing — is the attention even necessary, or would a simpler per-beam (non-pooled) MLP suffice?" Recommended single-variable test: hold data/k/vehicle/core identical and swap the attention head for a non-attention, non-pooling, structure-preserving encoder.
- No d08 anchor JSON (anchorless by construction; `state/anchors/` holds only the 5 paradigm streams).

## 4. Cross-stream R5 cards relevant to this stream
None. d08 is the anchorless paradigm-discovery stream (perception-architecture axis, orthogonal to the 5 training paradigms); no other stream's part 7 attacks the LIDAR-encoder-necessity question d08-B3 addresses.

## 5. Reopen candidates in this stream
None. Both d08-B1 and d08-B2 carry `reopen_candidate: false`.

## 6. What is UNKNOWN
The single open question, named by B2 part-6 Q3 and part-7 gap-(3), and confirmed as well-posed by this batch's websearch:
- **Is self-attention specifically necessary to recover B2's R~0.82, or does a simpler non-attention, angular-structure-PRESERVING encoder recover it?** B2's mechanism analysis localized the win to PRESERVED PER-BEAM STRUCTURE + proximity-scaled yaw steering — both LOCAL angular operations (find the contiguous free arc; steer toward it) — and found the global learned attention weighting seed-interchangeable. A **local-mixing** encoder that preserves the unpooled per-beam profile *should* recover the win if the field's "operator-agnostic, structure is what matters" result holds.
- **Which single point on the mixing-locality ladder is the most decisive one-slot test?** Ladder: B1 = global pool / no structure (R=0.611); per-beam MLP = zero cross-beam mixing; circular 1D-CNN = local ring mixing; B2 = global attention mixing (R=0.821). With one slot per batch, the choice is between per-beam-MLP (zero mixing) and circular-CNN (local mixing).
- **What is the minimal circular-CNN for a 64-beam ring** (kernel size, circular padding, layer count) that stays within the capacity guardrail (~B2's ~305k params, not an expressiveness-inflated arm)?
- Secondary (lower priority, not this slot): B2's ~20pp ID base-success seed-variance is a goal->yaw steering-gain operating-point invisible to val-loss; field fix is closed-loop checkpoint selection (abc.bot/RB2). Held as a future knob, not bundled into the necessity ablation (would add a second variable).
