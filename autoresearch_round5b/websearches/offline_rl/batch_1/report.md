# Websearch Report — Stream `offline_rl`, Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 3 | **WebSearch calls**: 9 | **Cap hit**: no

## Anchor framing
Anchor (FINAL, 3-seed [1,7,42], 6-density) `state/anchors/offline_rl.json`: composite_weighted **62.98 [60.44, 65.94]**. Anything inside that CI is seed/GPU noise. (B0 card cites 72.4 = fast-GPU tier; 62.98 is the official p100-tier number-to-beat, ~±2pp cross-GPU.)
Per-density: 0.01:98.7 | 0.02:97.7 | 0.04:92.7 | 0.08:67.3 | 0.12:44.7 | 0.16:35.0. OOD spatial generalization is the bottleneck.
Anchor recipe (B0): IQL, V5, action_history_dim=0 (66D), expectile 0.7, temperature 3.0, lr 3e-4 cosine, batch 256, ~200k steps (early-stopped), path_following reward, mixed-quality dataset astar_traj_frac_f21.hdf5 (21% failures), LIDARAttentionGaussianActor [256,256]+attention, use_layer_norm=True.
HARD constraint (§12.3): batch-1+ MUST port policy onto immutable (512,256,128) core (attention allowed as aux module). 3D-velocity action only; only IQL & CQL trainers wired.

## For the brainstormer
1. Mandated port to (512,256,128) core is likely an UPSIDE: field consensus is the final offline policy benefits from a larger/wider net for precise fitting; anchor's [256,256] may be under-capacity. Keep LIDAR-attention as aux module feeding wide core. **Preserve use_layer_norm=True on both actor and critic** — LayerNorm is the single most-cited stabilizer against OOD value extrapolation (DR3, RLPD).
2. Stay with **IQL over CQL** for this OOD-density problem: weighted-imitation (AWR) extraction generalizes to unseen states better than pessimism-based methods (GOAT); CQL over-conservatism suppresses the value generalization the high densities need.
3. Cheapest high-value knob: **raise IQL expectile τ from 0.7 toward ~0.8-0.9** (β/temperature comparatively insensitive). Higher τ = more optimistic value / stronger policy improvement.
4. Bottleneck is policy generalization to OOD eval states, not value fitting — data-side moves matter. Demonstration diversity beats near-optimal quality; the mixed-quality f21 dataset already aligns. Consider coverage diversity within the slice-only rule.
5. Offline→online is the sanctioned escape hatch if pure offline plateaus (RLPD, Cal-QL) but changes paradigm surface — likely fits better as d06/d07 hybrid. Recommend batch-1 stay offline-only: port-to-core + expectile + LayerNorm.

**Recommended slot shape**: IQL on (512,256,128) core + LIDAR-attention aux + LayerNorm + expectile ~0.8-0.9 on mixed-quality dataset — discharges §12.3 core-MLP TODO and pushes the two best-supported OOD levers (capacity + value optimism).

## Citations
- IQL (Kostrikov 2021) — https://arxiv.org/pdf/2110.06169
- CQL (Kumar 2020) — https://proceedings.neurips.cc/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf
- Cal-QL — https://arxiv.org/pdf/2303.05479
- RLPD — https://arxiv.org/pdf/2302.02948
- DR3 — https://arxiv.org/abs/2112.04716
- Role of Regularizations on Actors in Offline RL — https://arxiv.org/html/2409.07606v3
- GOAT (unseen-goal generalization) — https://arxiv.org/pdf/2305.18882
- Is Value Learning the Bottleneck — https://arxiv.org/html/2406.09329v1
- Offline AC Scales to Large Models — https://arxiv.org/pdf/2402.05546
