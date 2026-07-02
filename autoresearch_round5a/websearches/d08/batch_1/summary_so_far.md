# Summary So Far — Stream `d08`, Batch 1

## Current state relevant to this stream

`d08` is a **new** stream (`class: new`, `specificity: totally_new_idea` in
`autoresearch_round5a/project.yaml`) and is **anchorless**: per program.md §12.6,
"d08-d09 slots are **anchorless** (`card.anchor_reference = null`); the bar is the
card's `expected_falsification` clause, not a paradigm anchor." Confirmed empirically:
`experiment_cards/d08/` is empty and there is no `state/anchors/d08.json` (only the
five paradigm anchors exist). So there is **no prior card, no prior websearch, and no
benchmark composite** to re-derive for this stream. This is its first batch.

The job (per program.md §12.6) is to find **a genuinely new paradigm or architecture
outside the 5 paradigm streams** for LIDAR-only, density-OOD forest navigation.
Candidate territories named in §12.6 / lines 788-790:
- **World models** (DreamerV3 family)
- **Transformer policy backbones**
- **Generative obstacle prediction as an auxiliary task**
- **Episode-50 universal-failure mitigations**

The kkanbu oracle picks the territory; this search supplies field context for whichever
it commits to.

## Immutables that constrain any d08 idea (program.md §5)

Any proposal the brainstormer builds from this search must respect:
- **Perception: LIDAR only** - 64-beam ring, no depth/camera.
- **Locomotion frozen** - the low-level joint policy is fixed; d08 acts only at the
  navigation (velocity / waypoint) layer.
- **Core policy MLP hidden sizes `(512, 256, 128)` are immutable.** Only *auxiliary*
  modules around the core MLP are free (attention branches, encoders, prediction heads).
  So a "transformer backbone" or "world model" must wrap/feed the immutable core, not
  replace it.
- **Env `Go1NavigationForestEnvV5`**, 30x30 m room, obstacle-generation logic fixed.
- **Training distribution fixed at delta=0.04** (no curriculum). Optimization schedules OK.
- **Eval = the fixed six-density sweep** (delta in {0.01,0.02,0.04,0.08,0.12,0.16},
  weighted composite, divisor 9.0). The generalization gap d08 must attack is **train
  delta=0.04 -> test up to delta=0.16** (4x denser than training).
- Data scale ~10k demos (not 10x); sim-to-real out of scope.

## Known open questions for d08's topic

1. **Density OOD with frozen perception**: which novel paradigm best closes the
   train-0.04 -> test-0.16 gap when perception is LIDAR-only and the core MLP is fixed?
2. **World models**: do latent-dynamics / Dreamer-style models help *generalization*
   (not just sample-efficiency) when the test distribution is denser than training?
3. **Auxiliary generative prediction**: does predicting future LIDAR / obstacle
   occupancy as an auxiliary head improve density robustness of the policy?
4. **Transformer / set backbones**: are sequence/set-attention perception backbones a
   density-invariant inductive bias vs. the project's existing LIDAR-Attention baseline
   (§12.8 notes attention "relies on learned bias rather than structural invariance")?
5. **Episode-50 universal failure**: what is the cross-paradigm failure mode at long
   horizons, and what architectural mitigation generalizes across methods?

No prior d08 websearch exists (this is batch 1), so there is nothing to carry forward;
all field context below is sourced fresh.
