# Summary So Far — Brainstormer, Stream `d08`, Batch 4 (FINAL)

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/d08/batch_4/report.md` (+ `summary_so_far.md`, `iteration_{1,2}.md`).
- The batch-4 residual is now sharp: B3 changed BOTH globality AND the operator (global self-attention -> LOCAL circular conv), so the arc pins "GLOBAL all-beam mixing is necessary" but does NOT isolate "attention / content-based dynamic weighting SPECIFICALLY" from "any operator with a GLOBAL beam receptive field." The batch-4 test = a GLOBAL-RF, angular-resolution-preserving, NON-attention beam mixer.
- Five literature-grounded global-non-attention candidates surfaced (all global RF, angle-preserving, non-attention): (1) token-mixing MLP over the 64 beams (MLP-Mixer/circulant), (2) **dilated full-ring circular CNN** (WaveNet dilations {1,2,4,8,16,32} + circular pad), (3) GFNet frequency-domain global filter, (4) FNet unparameterized Fourier mix, (5) FiLM/SE global-broadcast (only if it MODULATES the per-beam profile, else it re-introduces B1's angle-blindness).
- **Websearch PRIMARY recommendation = the dilated full-ring circular CNN**: it is the MINIMAL single-variable upgrade of B3 -- same circular-conv operator, only the receptive field goes local->global via dilation. This most cleanly isolates "globality" from the conv-vs-attention operator axis (only change vs B3 = dilation/RF; only change vs B2 = attention->dilated-conv).
- Field prior (genuine, two-sided): FNet recovers only **92-97%** of attention's accuracy; gMLP needed a tiny bit of attention precisely on RELATIONAL/alignment tasks (SQuAD 70.1->80.9 F1). Threading gaps = dynamically selecting which beam carries the nearest obstacle ~= a relational/alignment operation -> a non-trivial chance the static global mixer recovers in-dist but NOT OOD-density retention. Pre-register an INTERMEDIATE outcome.
- CRITICAL (from B3 part-7 + websearch): VERIFY globality with `tools/lidar_head_receptive_field_probe.py` (RF spread >> +/-6 beams, non-diagonal heatmap) BEFORE the R comparison is trusted -- else a still-too-local mixer confounds the result.

## 2. Project conventions for this stream
Verbatim from program.md **section 12.8 Architecture conventions** (the LIDAR head family):
> - **MLP** (flat 64-dim input): respects no LIDAR symmetries; baseline.
> - **Circular CNN**: shift-equivariant on the ring (beam 63 <-> beam 0).
> - **PointNet** (set view): permutation-invariant; density-invariant by construction.
> - **Attention** (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather than structural invariance.
> - **PointNet++**: hierarchical set abstraction -- partially in scope if d08-d09 explores it.
> Specifying a non-default LIDAR architecture is an available design decision in any stream's slot proposal (assuming it doesn't violate the core-MLP immutability -- auxiliary perception heads around the core are free).

From program.md section 5 (immutable, design-binding): "Network hidden sizes for the core policy MLP: (512, 256, 128). Non-negotiable. Auxiliary modules around the core MLP may have their own dimensionalities -- those are free." And "Perception modality: LIDAR only."

## 3. Within-stream prior cards (R5)
Source: `experiment_cards/d08/batch_{1,2,3}/B{1,2,3}.json` parts 5-7. No d08 anchor JSON (confirmed `state/anchors/` has only the 5 paradigm streams) -- d08 is anchorless, `anchor_reference=null`.
- **d08-B1** -- PointNet density-INVARIANT max+mean set-pool head. FALSIFIED, R=0.611, composite 66.89 (single-seed). Mechanism (part 6): permutation-invariant pool made the output count-blind and nearly LIDAR-blind in speed; 61.6% of descriptor max-channels won by free beams. Part-7: target is density-EQUIVARIANCE, not invariance.
- **d08-B2** -- global self-ATTENTION over per-beam tokens (no pooling). CONFIRMED 3-seed, **R=0.821 +/-0.061** (per-seed 0.774/0.793/0.897), composite 72.33. Mechanism (part 6): win = ANGULAR-RESOLUTION-PRESERVED, PROXIMITY-SCALED YAW steering off the UNPOOLED 64-beam profile (LIDAR->yaw Jacobian 4-5x LIDAR->vx, rises 69-292x as obstacles close); speed pinned ~0.75 every seed; attention POLARITY seed-interchangeable (seed_2 attends near, seeds 1&3 far) -> load-bearing property is the preserved per-beam structure, NOT the specific attention weights. 305,412 params; fused width 224.
- **d08-B3** -- LOCAL circular-1D-CNN (kernel 5, 2 layers, padding CIRCULAR; single-variable swap vs B2). FALSIFIED, **R=0.616** (~=B1 floor), composite 60.39 (single-seed). 3-turn mechanism PROVED global-attention-necessity, not underfit: matched BC val floor (2.557e-4 vs B2 2.523e-4), 100k inert steps, dead steering map. **Turn-3 RF probe**: B2 per-beam channel RF spread 16.1 beams / only 18.9% mass within +/-6 (global, vertical-stripe heatmap); B3 RF spread **2.80 / 100% mass within +/-6** (strict local band) -- structurally incapable of an all-beam representation. 309,700 params; fused width 224 byte-matched to B2.

## 4. Cross-stream R5 cards relevant to this stream
None. d08 is the totally-new anchorless stream; no other stream's part-7 attacks a constraint specific to this LIDAR-head necessity arc. (Light scan only, per role section 3.3.)

## 5. Reopen candidates in this stream
None flagged `reopen_candidate: true` in B1/B2/B3.

## 6. What is UNKNOWN
The single live scientific question the whole B1->B2->B3 arc has been building toward:

**Is it GLOBAL MIXING (any operator with an all-beam receptive field) that recovers OOD-density retention, or SELF-ATTENTION SPECIFICALLY (content-based dynamic query-key weighting)?**

B3 cannot answer this because its single-variable swap conflated globality with the operator -- its RF was strictly local (+/-6 beams). The discriminating experiment must hold the convolution operator fixed (vs B3) and make ONLY the receptive field global, while preserving per-beam angular resolution and using NO content-based weights. Sub-questions:
- Does a content-INDEPENDENT global mixer reach B2's R~=0.82 (-> globality is sufficient, attention not special)?
- Or does it stall at the B1/B3 floor R~=0.61 (-> content-based weighting is specifically load-bearing)?
- Or does it land INTERMEDIATE (-> globality necessary, content-based weighting adds the remainder -- the FNet 92-97% / aMLP-gap pattern, which the field prior leans toward because gap-threading is a relational/alignment operation)?
- PRECONDITION: is the new mixer ACTUALLY global? The RF probe must confirm spread >> +/-6 beams and a non-diagonal heatmap BEFORE any R reading is trusted -- otherwise a still-too-local mixer confounds the answer (the exact failure B3's turn-3 diagnosed).
