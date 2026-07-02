# Websearch Report — Stream `d08` (totally-new, anchorless), Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 3 | **WebSearch calls**: 9 | **Cap hit**: no
d08 anchorless (anchor_reference=null); bar = card's expected_falsification clause. No batch-0.

## Framing
Sibling-anchor calibration (NOT this stream's bar): privileged_rl 85.8, pure_rl 83.0, pil_control 78.7, pil_trajectory 63.4, offline_rl 63.0. Competitive ceiling ≈83-86. A d08 idea is "genuine" if it teaches WHY policies generalize across density (win or lose).
Immutables: LIDAR-only (64 beams, ring), core MLP (512,256,128) immutable but aux modules free (§12.8 lists PointNet/PointNet++ in-scope), frozen loco, V5 env, train δ=0.04, no curriculum, k=1 default. §13.6 perceptual-symmetry is solved-but-instrumented (don't re-litigate).

## For the brainstormer
- **Strongest "genuine" novel lever: a density-invariant set-encoder perception head** over the 64 LIDAR beams feeding the immutable core MLP. Point-cloud literature: nets trained at one density degrade at others; PointNet++ MSG/MRG and DPointNet/DAPNet++ are purpose-built density-adaptive operators — precise match to "train δ=0.04, generalize 16× density sweep." Treat LIDAR as a set/point view; permutation/cardinality invariance = density-invariance by construction. In-scope §12.8, respects core immutability. Falsifiable claim: "a density-adaptive set head beats flat-MLP more at OOD (δ≥0.08) than in-distribution."
- Frame DPointNet insight: forests are "multi-density but scale-invariant" → density-oriented operators, not scale-oriented receptive-field growth.
- **Fallback A — generative obstacle/occupancy completion aux head** (LOPR/ProxMaP/OccGen): partial-to-complete hallucination from sparse LIDAR; self-supervised, reduces crash rates.
- **Fallback B — latent-predictive self-supervision (JEPA/TD-JEPA/next-LIDAR-scan prediction)** aux loss: latent-space prediction robust to irrelevant changes; lower-risk than full world model.
- CAVEAT on world-model (Dreamer) route: strongest published nav WM (DreamerNav) gets generalization from CURRICULUM, which §5 forbids. A d08 WM must get density robustness WITHOUT curriculum and keep core MLP as actor (WM purely aux) — meaningful risk for single-seed anchorless slot. Prefer architectural-invariance route as primary.

## Citations
- PointNet++ (density-adaptive MSG/MRG) — https://arxiv.org/pdf/1706.02413
- DPointNet (density-oriented) — https://arxiv.org/abs/2102.03747
- DAPNet++ — https://link.springer.com/article/10.1007/s12145-024-01543-9
- DreamerNav (curriculum caveat) — https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1655171/full
- Self-supervised point-cloud prediction — https://arxiv.org/pdf/2110.04076
- LOPR latent occupancy prediction — https://arxiv.org/html/2210.01249
- ProxMaP — https://arxiv.org/pdf/2305.05519
- TD-JEPA — https://arxiv.org/abs/2510.00739
- Auxiliary tasks & representation dynamics (Lyle 2021) — https://proceedings.mlr.press/v130/lyle21a/lyle21a.pdf
