# Brainstormer Report — Stream `pure_rl`, Batch 1

**Stream**: pure_rl
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist in this stream)

## Slot
- **Category**: pure_rl / observation-robustness regularization (fixed-level LIDAR observation-noise injection during PPO)
- **Motivation**: The pure_rl anchor (composite 83.0) is saturated in-distribution (0.01:100 | 0.02:100 | 0.04:96) and collapses OOD (0.08:87 | 0.12:69 | 0.16:73); the composite up-weights OOD (6.0/9.0 of the weight at δ≥0.08). With δ locked at 0.04 and curriculum forbidden, the only train-time surface that can be made to resemble a denser scene is the observation. Test whether pure_rl's density collapse is perceptual brittleness (recoverable by train-time LIDAR perturbation) rather than policy capacity — a genuine why-question either way (§1).
- **Concrete config**: Mutate the `pure_rl-B0` recipe by exactly one knob. Keep all B0 hyperparameters (entropy_cost=1.72e-4, lr=8.46e-4, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8), the restore base `.../Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`, the core MLP (512,256,128) for policy+value, the symmetric critic, the reward weights, and `action_history_len=3` (75D) — all identical to B0. **Add** a training-only LIDAR observation-noise term: additive Gaussian noise on the 64-beam LIDAR component of the obs, `σ = 0.05` in normalized-range units (≈0.5 m on the 10 m max_range), held **constant** across all training steps, with the noisy LIDAR clipped to its valid range; gate the noise ON during training and **OFF at evaluation** (clean scans — eval pipeline immutable). σ is the primary follow-up tunable. Run under the 1+2 seed protocol (seeds [1] then [2,3]); score 6-density vs anchor 83.0.
- **Expected outcome**: OOD lift with low-density held: δ=0.12 69%→~78-82% (+9-13 pp), δ=0.16 73%→~78-82% (+5-9 pp), δ=0.08 87%→~89-91% (+2-4 pp), δ≤0.04 held ~96-100%. Projected weighted composite ≈ 87-90 (Δ ≈ +4 to +7 over anchor 83.0).
- **Expected falsification**: Hypothesis H (fixed-level LIDAR observation-noise injection during PPO training improves pure_rl OOD density generalization) is FALSIFIED if the 3-seed mean composite does not exceed the anchor (83.0) by ≥3 points — equivalently, if OOD success at δ≥0.08 does not rise by ≥5 pp without a >2 pp in-distribution (δ≤0.04) loss.
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only: noise added to LIDAR beams, no new modality. (2) Loco frozen: untouched, absolute-path reference. (3) Env fundamentals fixed: noise is an observation-space transform (§5-permitted), obstacle-generation/physics/room unchanged. (4) Eval pipeline fixed: six-density sweep + composite weighting unchanged; noise gated OFF at eval. (5) Data scale fixed: pure RL uses no demos. (6) Core MLP (512,256,128) immutable: network_factory unchanged, no aux head. (7) Env = Go1NavigationForestEnvV5: unchanged. (8) No curriculum: noise σ is a single constant across all steps (not ramped); δ=0.04 and all env/reward/goal params fixed across training; §5 classes exploration-noise as non-curriculum.
- **Anchor reference**: null (paradigm stream — compared against own anchor `state/anchors/pure_rl.json` = 83.0, non-provisional; per ADR 0009 paradigm-class policy).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — batch 1 is the first experimental batch) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | pure_rl / obs-robustness regularization | Add fixed-level (σ=0.05) Gaussian LIDAR observation-noise during PPO to the B0 recipe (all else identical); test whether OOD density collapse is perceptual brittleness | filled |
