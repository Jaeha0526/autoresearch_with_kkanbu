# Websearch Report — Stream `pil_control`, Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 3 | **WebSearch calls**: 8 | **Cap hit**: no

## Anchor framing
Anchor `state/anchors/pil_control.json`: composite_weighted **78.72**, single-seed (2024), obs_dim=66, k=0.
Per-density: 0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | 0.12:70 | 0.16:62. Dominant failure = dense-density OOD collapse (~30pp drop δ=0.04→0.16). Textbook BC covariate shift / error compounding on states denser than the δ=0.04 demos.
Constraints: canonical v5_clean.hdf5 fixed (slice-only for k≤3), core MLP (512,256,128) immutable, LIDAR-only, data scale fixed. B0 card mandates k=0 to avoid obs-dim confound.

## For the brainstormer
1. Aim batch at dense-density OOD (δ≥0.08) — all weighted-composite headroom is there; in-distribution saturated.
2. **Top candidate (cheap, no re-collection, §5-clean): training-time LIDAR augmentation** — random beam/ray dropout (p~0.1-0.3) + small Gaussian range jitter on the 64-beam slice of v5_clean.hdf5. Directly desensitizes to obstacle density. Best risk/reward single lever.
3. Second candidate: **Conv1D LIDAR encoder** around the immutable core (1-2 conv layers over 64 beams → FC → core MLP). Aux module, explicitly allowed; spatial-structure inductive bias the flat MLP lacks.
4. Treat action-history k as a HAZARD not a free win: copycat/causal-confusion literature predicts k=0→1 can HURT a velocity-BC policy under distribution shift (matches B0's k=0 H1 finding). Keep k=0 conservative baseline; isolate any k change.
5. Stable-BC is a credible regularization-only upgrade (data-preserving, smoother+robust) but highest implementation cost (Jacobian/stability term); dropout is trivial fallback.
6. Validation: anchor single-seed (zero-width CI) — require multi-seed mean±bootstrap CI, clear ~1.4pp determinism floor before claiming a beat of 78.72.

## Citations
- Stable-BC (Controlling Covariate Shift) — https://arxiv.org/abs/2408.06246
- DrilDICE (NeurIPS 2024) — https://openreview.net/forum?id=lHcvjsQFQq
- DART noise injection — https://arxiv.org/abs/1703.09327
- Fighting Copycat Agents (causal confusion) — https://arxiv.org/abs/2010.14876
- Spatiotemporal Attention LiDAR Nav — https://arxiv.org/html/2310.19670
- Rethinking Data Aug for Robust LiDAR — https://arxiv.org/html/2407.02286v1
- LidarAugment — https://arxiv.org/pdf/2210.13488
