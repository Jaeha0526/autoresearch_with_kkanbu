# Brainstormer Report — Stream `d08`, Batch 4 (FINAL)

**Stream**: d08
**Batch**: 4
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in B1/B2/B3)

## Slot
- **Category**: Novel perception architecture — a GLOBAL-receptive-field, angular-resolution-preserving, NON-attention beam mixer (**dilated full-ring circular CNN**) feeding the immutable core MLP. The decisive globality-vs-attention-specificity necessity cut for the d08 arc.

- **Motivation**: The B1→B2→B3 arc proved GLOBAL all-beam mixing is necessary (B1 invariant-pool R=0.611 FALSIFIED; B2 global self-attention R=0.821 CONFIRMED; B3 local circular-CNN R=0.616 FALSIFIED), but B3's single-variable swap conflated globality with the operator — its per-beam channel RF was strictly LOCAL (±6 beams, spread 2.80 vs B2's 16.1), structurally incapable of an all-beam representation. The residual, live, final-batch question: is it GLOBAL MIXING (any operator with an all-beam RF) or SELF-ATTENTION SPECIFICALLY (content-based dynamic weighting) that recovers OOD-density retention? This slot isolates exactly that variable.

- **Concrete config**: PIL-control velocity BC, byte-matched to B2/B3. Reuse `data/imitation/forest/h1_clean.hdf5` (k=1/69D, sliced from the canonical bundle; NO re-collection). New `LIDARDilatedCircularCNN{FeatureExtractor,ControlNetwork}` siblings to B3's classes in `src/navigation/networks/student_policy_network.py`, wired via `--perception-head dilated_circular_cnn` → `architecture_type="lidar_dilated_circular_cnn"`. **The ONLY operative change vs B3 = the LIDAR-branch receptive field**: replace B3's 2× local `nn.Conv(kernel=5, padding='CIRCULAR')` with **6 stacked `nn.Conv(kernel_size=3, kernel_dilation=d, padding='CIRCULAR')` layers, d ∈ {1,2,4,8,16,32}** (WaveNet dilation doubling) + ReLU; **conv_features=32** (reduced from B3's 64 to hold params ≤ B2's 305,412). Receptive field = 1 + 2·(1+2+4+8+16+32) = 127 ≥ 64 beams → spans the full ring. Derive exactly as B3: per_beam_profile = 1-ch circular conv → sigmoid → (B,64) (unpooled structure-preserving channel); x_lidar = mean-pool-over-beams → Dense(64) ReLU. **Fused = [x_goal(64), x_lidar(64), per_beam_profile(64), x_history(32)] = 224, byte-identical to B2/B3** → immutable core (512,256,128) via `fusion_hidden_sizes=(512,256,128)` + pre-train assert → tanh·expert-scale 3D velocity. All else byte-matched to B2/B3: 600k steps, batch 512, LR 1e-3 cosine, 1000 warmup, min-lr-ratio 0.01, patience 50, min-improvement 0.001; goal branch (64,64); history branch (32). Target params [300k, 305,412]; builder may trim a layer/channel to fit the budget **provided RF still spans ≥64 beams**. Eval: `configs/Go1NavigationForestEnvV5/pil_control/evaluation_config.py` (pil_mode, six-density sweep, evaluator auto-derives k=1). **MANDATORY analysis gate**: run `tools/lidar_head_receptive_field_probe.py` (new checkpoint vs B2 vs B3) **BEFORE** trusting R — acceptance = RF spread ≫ ±6 beams (comparable to B2's ~16, definitely not B3's 2.80) + non-diagonal heatmap (<~50% mass within ±6); plus `tools/lidar_head_steering_probe.py` for the proximity-scaled LIDAR→yaw map. If the mixer is still local, the R reading is void/confounded → deepen dilation or add layers and re-eval. Seeds: 1 first; 2+3 gated on non-crater (single-seed-final acceptable if clearly falsified, per d08 paradigm-discovery allowance).

- **Expected outcome**: Primary metric R = mean(succ@{0.08,0.12,0.16})/succ@0.04, referenced to B2 R=0.821±0.061 (win) and B1/B3 R≈0.611–0.616 (floor). Pre-registered, conditional on RF-globality being confirmed: most-likely outcome is **INTERMEDIATE R ∈ 0.65–0.78** (field prior: FNet recovers only 92–97% of attention; gap-threading is a relational/alignment operation → static global mixing recovers partially but not fully). Upper branch R≥0.78 → globality is the mechanism (attention sufficient, not necessary); lower branch R≤0.65 → self-attention specifically load-bearing. Composite expected in the 60–72 band tracking R.

- **Expected falsification**: Hypothesis H_d08-B4 — that a GLOBAL-receptive-field, angular-resolution-preserving, NON-attention dilated circular-CNN beam mixer fully recovers B2's OOD retention (globality alone is the mechanism) — is FALSIFIED if, **conditional on `tools/lidar_head_receptive_field_probe.py` confirming global mixing (RF spread ≫ ±6 beams, non-diagonal heatmap)**, the high-density retention ratio R does not reach within B2's seed noise of 0.821 (i.e. R < 0.78). Two-sided: if additionally R ≤ 0.65 (B1/B3 floor), the stronger conclusion holds that SELF-ATTENTION SPECIFICALLY / content-based dynamic weighting is load-bearing; an INTERMEDIATE R (0.65–0.78) means globality is necessary but content-based weighting adds the remainder. If the RF probe shows the mixer is still local (spread ≈ ±6), the R reading is void/confounded and the experiment is inconclusive, not falsified.

- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence in [iteration_1.md](iteration_1.md) §4.5 block): (1) LIDAR-only input; (2) loco frozen, 3D-velocity hand-off, no gradients in; (3) Go1NavigationForestEnvV5 / 30×30 / obstacle-gen untouched; (4) immutable six-density sweep + fixed composite weighting, only target density varies; (5) reuse h1_clean.hdf5 k=1/69D, no re-collection, no 10× scale-up; (6) core MLP (512,256,128) immutable with pre-train assert, dilated CNN is the free auxiliary module, fused width 224 unchanged; (7) env = V5; (8) no curriculum — fixed δ=0.04 throughout, LR cosine/warmup are permitted optimization-side schedules.

- **Anchor reference**: null (d08 anchorless by construction, per ADR 0009 d08/d09 path).

- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none flagged `reopen_candidate` in B1/B2/B3) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | Global non-attention beam mixer (dilated full-ring circular CNN) | Hold the circular-conv operator fixed vs B3, make ONLY the RF global (WaveNet dilations {1,2,4,8,16,32}, RF=127≥64); verify globality with the RF probe, then read two-sided R vs B2's 0.821 / B1-B3's 0.61 to decide GLOBALITY-vs-ATTENTION-specificity | filled |
