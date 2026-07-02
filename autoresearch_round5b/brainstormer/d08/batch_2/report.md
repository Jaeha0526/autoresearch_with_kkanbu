# Brainstormer Report — Stream `d08`, Batch 2

**Stream**: d08 (totally-new / paradigm-discovery, anchorless)
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: novel perception architecture — density-EQUIVARIANT attention-over-beams LIDAR head (per-beam tokens + learned clutter-sensitive attention weights, no permutation pooling) feeding the immutable core MLP; BC (pil-control velocity) vehicle. Direct mechanistic successor to the FALSIFIED B1 set head.

- **Motivation**: d08-B1 falsified density-INVARIANCE with a pinned representational mechanism — max+mean pooling collapsed the 64-beam angular profile into a free-space-dominated descriptor (61.6% of channels won by free beams), made the policy count-blind and its forward-speed nearly LIDAR-blind (vx bit-invariant to 0->32 added obstacles), so it could neither thread gaps nor add caution -> collision-dominated, monotone-in-density OOD failure (R=0.611 vs flat-MLP 0.779, composite 66.89). B1 §7 opened density-EQUIVARIANCE (angular-resolution-preserving, clutter-sensitive representation) as the corrected design target and named "Attention-over-beams" as the next step. This slot tests that inverse principle with the single cleanest variable swap.

- **Concrete config**:
  - *Vehicle (matched to B1 to isolate the head):* PIL-control velocity BC via `bc_trainer.py` with `architecture_type="lidar_attention"`. Data: `data/imitation/forest/h1_clean.hdf5` (k=1 / 69D — the SAME pre-sliced file B1 used; reuse, no regeneration). Optimizer matched to the pil_control template: 600k steps, batch 1024, LR 1e-3 cosine, 1000 warmup, min-lr-ratio 0.01, patience 50, min-improvement 0.001.
  - *Architecture (the only changed variable vs B1):* `LIDARAttentionControlNetwork` / `LIDARAttentionFeatureExtractor` — 64 LIDAR beams -> per-beam token (range + learned positional embedding), 4-head self-attention, `lidar_hidden_size=64`, per-beam sigmoid attention weight, attention-weighted aggregation; fused = [goal_features, lidar_features, attention_weights, k=1 action history] -> core MLP. **CRITICAL BUILD OVERRIDE: set `fusion_hidden_sizes=(512,256,128)`** — the class default is `(256,128)`, which would violate §5's immutable core. Output: tanh*expert-scale 3D velocity, identical scaling to the B1/flat-MLP baseline.
  - *Comparison:* attention head vs (a) the PERFECTLY MATCHED d08-B1 set-head arm (R=0.611, same data/k/vehicle/core) — primary confound-free reference; (b) flat-MLP pil_control anchor R=0.779 (k=0/66D, normalized-R aspirational only). Full six-density eval via `configs/Go1NavigationForestEnvV5/pil_control/evaluation_config.py` (`pil_mode=True`; evaluator auto-derives k=1 from the 69D checkpoint).
  - *Seeds:* seed 1 first; seeds 2+3 only if not cratered/falsified (§4.4); single-seed-final permitted if falsified (§12.6).
  - *Analysis hooks (existing tools):* `tools/jacobian_sensitivity_by_region.py` (supports `lidar_attention`) to confirm LIDAR sensitivity rises as obstacles approach; `tools/density_behavior_clearance_analysis.py` to test whether forward speed now modulates with density (caution restored). Both directly target the equivariance signatures B1 lacked.

- **Expected outcome**: composite moves via OOD (delta>=0.08) success. The clutter-sensitive attention representation should restore both gap-threading (per-beam angular resolution retained) and caution (speed conditioned on attention-weight mass) — the two behaviors B1 structurally forbade. Expected R_attn ~0.74-0.85 (vs B1 0.611; flat-MLP 0.779), composite plausibly 76-85. Reportable finding is the OOD-relative retention delta R vs the matched B1 arm, not the absolute number (capacity guardrail: target R, not expressiveness).

- **Expected falsification**: Hypothesis H_d08-B2 — that a density-EQUIVARIANT attention-over-beams LIDAR head (angular-resolution-preserving, clutter-sensitive), with paradigm/data/k/core-MLP held identical to the falsified B1 set head, recovers the OOD-density retention that the density-INVARIANT pool destroyed — is **FALSIFIED if** the attention head's high-density retention ratio R = mean(success at delta in {0.08,0.12,0.16}) / success(delta=0.04) does **not** exceed the matched d08-B1 set-head's R (0.611) by at least **+10 percentage points** (i.e. R_attn < 0.711).

- **Immutables self-check**: pass — all 8 §5 immutables respected with positive evidence (iteration_1.md §4.5 block). (1) LIDAR-only: head consumes only 64 beams + goal + k=1 history. (2) Locomotion frozen: BC outputs velocity, loco loaded read-only at eval, no gradient path in. (3) Env fundamentals fixed: existing V5 demos, unmodified V5 env. (4) Eval pipeline fixed: pil_control six-density sweep, fixed composite weights. (5) Data scale fixed: reuse `h1_clean.hdf5` (~8.65M, same as B1), no re-collection. (6) Core MLP (512,256,128): the one risk item — class default `fusion_hidden_sizes=(256,128)` is **explicitly overridden to (512,256,128)**; attention extractor is the free auxiliary module. (7) Env V5: pil_control V5 eval config. (8) No curriculum: fixed demo set, no density/obstacle/reward schedule; cosine LR + warmup are §5-permitted optimization-side schedules.

- **Anchor reference**: `null` (d08 anchorless by construction, §12.6 / ADR 0009; bar is the `expected_falsification` clause referenced against the matched B1 arm, not a paradigm composite).

- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d08-B1 `reopen_candidate: false`; no prior skipped slots) | n/a | n/a | n/a |

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | density-equivariant attention-over-beams LIDAR head (BC) | Swap B1's count-collapsing pool for an angular-resolution-preserving, clutter-sensitive attention head — single matched variable vs B1 — to test whether equivariance recovers the OOD retention invariance destroyed | filled |
