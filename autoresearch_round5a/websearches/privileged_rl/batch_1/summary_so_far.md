# Summary So Far — Stream `privileged_rl`, Batch 1

## Current state relevant to this stream
The stream's batch-0 anchor (`state/anchors/privileged_rl.json`) is **non-provisional, single-seed** (all six densities present), so its `composite_weighted` is a usable numeric threshold. It is the strongest anchor in the round.

- **Anchor benchmark**: `composite_weighted = 85.83` (degenerate CI [85.83, 85.83], single-seed 2024). Per program.md §2 / ADR 0003 this is the WEIGHTED cross-density composite (weights [1.0,1.0,1.0,1.5,2.0,2.5] over densities [0.01,0.02,0.04,0.08,0.12,0.16], divisor 9.0; per-density central tendency = mean). The B0 card's "90.3" is the *plain* 6-density mean — the 85.83 weighted figure is the real bar.
- **Per-density success**: 0.01->99 | 0.02->100 | 0.04->99 | 0.08->91 | 0.12->89 | **0.16->64**.
- **Dominant failure mechanism**: a single high-density cliff. The policy holds >=89% through delta=0.12, then drops 25 pts to 64% at delta=0.16 — the most heavily weighted cell (2.5). Because the weak cell is also the most-weighted, essentially all composite headroom lives at delta=0.16; delta<=0.12 are near-ceiling and a change that erodes them loses composite. No mechanism-analysis cards exist yet (only `batch_0/B0.json`, parts 6-7 null), so the cliff is inferred from the per-density curve.

**Recipe to mutate** (B0 `recipe`): brax PPO with **privileged critic** (asymmetric AC; critic sees `privileged_state` = state + normalized waypoints, actor sees 64D LIDAR + base state), V5 75D obs (k=3 action history), non-curriculum training at density 0.04, `circle_radius=0.3`. rl_config: entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8. Per §4.5, batch 1 proposes a **modification** aiming to beat 85.83 under the full 1+2 seed protocol.

## Relevant prior websearch reports
None — this is batch 1; no batch_0 websearch exists.

## Known open questions
- Which mechanism within §12.2 (asymmetric AC vs privileged-obs distillation) lifts the delta=0.16 cell without eroding the saturated delta<=0.12 cells?
- Is the cliff a *perception* limit (64D LIDAR under-resolving dense clutter) or an *exploration/credit-assignment* limit (PPO under-exploring tight-gap maneuvers)? They point to different levers.
- Is the privileged critic already extracting all the value of `privileged_state`, or would *richer* privileged signals (dense obstacle geometry, nearest-k clearance) sharpen the advantage exactly where the LIDAR-only actor is most ambiguous?
- Does action-history length k (anchor used k=3; §12.2 default k=1) interact with the high-density cliff?
