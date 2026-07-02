# summary_so_far — Stream `offline_rl`, Batch 4

## Current state relevant to this stream

Anchor (state/anchors/offline_rl.json): composite_weighted = 62.98 (95% CI
[60.44, 65.94]; 3-seed mean). Any claim inside that CI is seed noise. Anchor is an
IQL LIDARAttentionGaussianActor [256,256]+attention on expert-only V5 demos. Per-density
anchor success: 0.01=98.7, 0.02=97.7, 0.04=92.7, 0.08=67.3, 0.12=44.7, 0.16=35.0 — the
up-weighted OOD tail (0.08/0.12/0.16) is where score is lost.

Dominant failure (B3 parts 6/7) — IQL CRITIC VALUE-SCALE DIVERGENCE, carrier localized:
OFN renormalizes the critic body to the unit sphere, so |q| approx ||w_qout||, and the
UNBOUNDED q_out/v_out LINEAR HEAD weight-norm grows ~1:1 monotonically with q_mean
(64->216, corr 0.83), never reaching a fixed point. Grad-clip bounds the per-step update,
not the attractor. Under inflation the eval critic COLLAPSES to a state/action-blind
CONSTANT (V std 0.000, Q=V=67.7 across states AND actions) -> advantage~0 -> AWR uniform
-> actor degenerates to pure BC. Composite 62.28 ~= anchor 62.98 = BC ceiling.
Reward is UNNORMALIZED (sparse_goal+10 + dense_distance + collision_penalty), target
scale ~r/(1-gamma) ~200 at gamma=0.99 -> pressure driving head inflation.

## Relevant prior websearch reports

batch_3/report.md established: failure = TD self-excitation (SEEM NeurIPS'23) / feature
co-adaptation (DR3 ICLR'22). Output Feature Normalization (Hussing 2024) "fully
mitigates" diverging Q and was ADOPTED in B3. Generic LayerNorm insufficient (Lyle 2024;
does not bound param-norm growth). B3 gap: OFN bounds BODY, HEAD still unbounded.

## Known open questions (B4 mandate, part 7)

1. Directly bound q_out/v_out output-head weight-norm (weight-norm clip / spectral norm /
   L2 / fixed-scale head) — OFN does not touch the head.
2. Reward normalization / value scaling to shrink bootstrap target (cheapest co-lever).
3. Preserve action-discrimination in Q (avoid constant-Q collapse) so a real advantage
   exists for AWR.
4. (Weaker) DR3 / feature-rank regularizers vs head-norm approach.
Respect §5 immutables: frozen loco, (512,256,128) core, six-density eval, no curriculum;
do NOT re-add actor stabilizers.
