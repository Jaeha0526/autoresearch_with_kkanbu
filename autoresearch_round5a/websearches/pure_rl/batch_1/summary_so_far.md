# Summary so far — Stream `pure_rl`, Batch 1

## Current state relevant to this stream

This is a human-seeded paradigm stream. Batch 1 must propose a **modification of the
batch-0 PPO recipe** that beats the anchor under the full 1+2 seed protocol
(program.md §4.5).

**Anchor (number-to-beat)** — `state/anchors/pure_rl.json` (`source_card: pure_rl-B0`):
- `composite_weighted` = **83.0** (weighted, divisor 9.0 per program.md §2). `single_seed: true`,
  `provisional: false`, all six densities present, `obs_dim: 75` (k=3 action history).
- CI is degenerate (`[83.0, 83.0]`) because it is a single seed (`seeds_used: [2024]`).
  Per program.md §2 the eval determinism floor is ±0.3 pp once the G1 guard is in; treat any
  batch-1 composite within ~a few pp of 83.0 as inside seed/eval noise, not a real improvement.
- Per-density success rate (mean), from the anchor JSON:
  | δ | 0.01 | 0.02 | 0.04 | 0.08 | 0.12 | 0.16 |
  |---|------|------|------|------|------|------|
  | success % | 100 | 100 | 96 | 87 | 69 | 73 |
  | weight | 1.0 | 1.0 | 1.0 | 1.5 | 2.0 | 2.5 |

**Dominant failure mechanism (re-derived from the anchor's per-density curve).** No part-6/7
mechanism cards exist yet in this stream (`experiment_cards/pure_rl/` holds only `batch_0/B0.json`,
whose `6_analysis`/`7_gap_and_future` are null). The signal must therefore come from the density
curve itself: the policy is saturated in-distribution (100/100/96 at δ ≤ 0.04) and **collapses
out-of-distribution** — it loses 27 pp at δ=0.12 and 23 pp at δ=0.16, which are exactly the
heavily-weighted densities (weights 2.0 and 2.5). Because the composite weights OOD survival, the
entire gap to a higher score lives in δ ∈ {0.08, 0.12, 0.16}. The non-monotone 69→73 dip at 0.12
vs 0.16 is within single-seed noise and should not be over-read. **The mechanism question for the
search: what changes a δ=0.04-trained PPO policy so it survives denser-than-trained clutter
(tighter gaps, more frequent close obstacles) without retraining on denser data (curriculum is
immutably disallowed, program.md §5).**

**Recipe being modified** (B0 `recipe.rl_config`): brax PPO, V5 75D obs (k=3), policy/value
[512,256,128] (immutable core), `entropy_cost=0.000172`, `learning_rate=0.000846`,
`discounting=0.9908`, `gae_lambda=0.9359`, `batch_size=10240`, `unroll_length=20`, restore-continuation.
Reward (program.md §12.1): `collision=-10`, `fall=-50`, `goal_reached=250`, `goal_progress=50`,
`goal_distance=-0.01`, `boundary=-0.5`, `velocity_smoothness=-1` (kkanbu-tunable).

**Permitted batch-1 levers** (program.md §5, §12.1): reward shaping / collision weighting /
`velocity_smoothness_scale`; trust-region / exploration knobs (`entropy_cost`, lr, schedule, warmup,
`gae_lambda`, `discounting`); `action_history_len` k in {0,1,2,3} (anchor used k=3; R5 default is k=1);
obs/normalization tweaks around the frozen core MLP. **Disallowed:** new losses/paradigms/architectures
beyond aux modules, curriculum / changing the δ=0.04 training distribution, depth/camera (LIDAR only),
unfreezing locomotion.

## Relevant prior websearch reports

None. This is batch 1; `websearches/pure_rl/batch_0/` does not exist.

## Known open questions

1. Which single-axis PPO change most improves OOD (δ>=0.08) survival without re-training on denser
   data — exploration/trust-region (entropy, KL/clip, gae_lambda) vs reward shaping (collision
   weighting, distance shaping) vs robustness (domain randomization of obstacle placement at the
   fixed δ=0.04, observation noise)?
2. Does PPO at δ=0.04 fail OOD because of *behavioral conservatism* (too-wide margins learned for
   sparse clutter, no reactive close-quarters skill) or *perceptual brittleness* (LIDAR features
   out-of-distribution at high density)? Different mechanisms imply different levers.
3. Is the goal-pursuit-vs-collision-avoidance conflict (a recurring cross-paradigm failure mode in
   this repo) the proximate cause of the high-density collapse, and if so does collision-weight or
   progress-reward rebalancing shift it?
