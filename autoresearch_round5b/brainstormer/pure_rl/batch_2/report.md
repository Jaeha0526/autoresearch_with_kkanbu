# Brainstormer Report — Stream `pure_rl`, Batch 2

**Stream**: pure_rl
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: pure_rl / reward shaping — fixed velocity-dependent proximity caution penalty (speed x clearance coupling) during PPO.
- **Motivation**: The pure_rl anchor (83.0) is saturated in-distribution and collapses OOD, with 6.0/9.0 of the composite weight at delta>=0.08. Batch-1 (sigma=0.05 LIDAR obs-noise) was FALSIFIED: it produced a sign-stable TRADE (delta0.12 +7.7 / delta0.16 -9.7), 0% timeout, and forward speed that INCREASES into visible obstacles at a constant ~0.88 m margin — a single density-blind, clearance-blind commit law. Mechanism analysis pinned the root cause as caution that is NOT coupled to local clutter or speed: B0/B1's `collision=-10` is a BINARY (impact-speed-independent) penalty and `boundary=-0.5` is distance-only. Literature (1702.02302; mdpi 14/22/4446) states a velocity-DEPENDENT proximity penalty is exactly what makes RL agents brake. Couple caution to (local proximity x forward speed) so braking emerges under clutter at a single training density — the density-adaptive trait the strong-OOD streams (d06/d10/privileged_rl) show and pure_rl lacks.
- **Concrete config**: B0 recipe verbatim — entropy_cost=1.72e-4, lr=8.46e-4, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8; restore base `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`; core MLP (512,256,128) policy+value; symmetric critic; action_history_len=3 (75D); ALL 7 existing reward weights unchanged (collision=-10, fall=-50, goal_reached=250, goal_progress=50, goal_distance=-0.01, boundary=-0.5, velocity_smoothness=-1); entropy untouched (constant, no decay). **ADD exactly one fixed reward component** `proximity_speed` with scale **-2.0**: `caution_cost = p_boundary(min_dist) * clip(|v_fwd_cmd| / v_cmd_max, 0, 1)`, where `p_boundary in [0,1]` reuses the EXISTING `_cost_boundary` normalized proximity (inverse-distance, steep/late-onset, gated to 0 beyond d_safe = d_coll + boundary_safety_margin(0.5); ~0 in open space) and `v_fwd_cmd` is the forward component of `info["hierarchical_velocity_commands"]` (already plumbed for velocity-smoothness). The product is ~0 in open space (p=0) and ~0 when slow near obstacles (v=0) — it penalizes ONLY "fast-and-close," incentivizing braking proportional to local proximity. Emitted by `_get_reward`, weighted via `config.reward_config.scales.proximity_speed`; constant across all training steps; TRAINING-only (eval config omits the key -> term inert at eval, pipeline untouched). Run under the 1+2 seed protocol (seeds [1] then [2,3]); score 6-density vs anchor 83.0. Primary batch-3 tunable = the -2.0 magnitude (and the v-normalization constant).
- **Expected outcome**: dense speed-clearance coupling -> braking under local clutter -> larger effective spacing where obstacles are within d_safe frequently (delta>=0.08). delta=0.16 73->78-82 (+5-9), delta=0.12 69->76-80 (+7-11), delta=0.08 87->88-90 (+1-3), delta<=0.04 held within -1 pp (gated, late braking preserves path efficiency). 3-seed composite 83 -> ~86-88 (+3 to +5). Unlike B1: a coverage GAIN concentrated at the densest cells, not a band-for-band trade — because the policy retains full LIDAR precision and merely ADDS speed modulation.
- **Expected falsification**: Hypothesis H (a fixed speed-gated proximity caution penalty induces density-adaptive braking that recovers pure_rl OOD density generalization) is FALSIFIED if the 3-seed mean composite does not exceed anchor 83.0 by >=2 points, OR if mean OOD success across the three delta>=0.08 cells does not rise by >=4 pp without a >2 pp in-distribution (delta<=0.04) loss — in particular if delta=0.16 fails to rise (the B1 reverse-trade, or a global over-caution slowdown signalled by rising timeout, reappears).
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence in iteration_1.md). Key points: (1) LIDAR-only holds — the new term reads ground-truth `obstacle_positions` + velocity command as TRAINING signals only (as B0's existing `_cost_collision`/`_cost_boundary` already do); they never enter the 75D policy observation. (8) No curriculum — the `proximity_speed=-2.0` weight is constant across all training steps; training density (delta=0.04), room, obstacle-gen params, the other reward weights, and goal distribution are all fixed across steps; `caution_cost` is a fixed function of the current state, not a step-indexed schedule; entropy held constant. This is the explicitly-permitted "fixed (constant-across-steps) reward reshaping." (4) Eval pipeline fixed — term keyed in training config only; eval config omits it so it is inert at eval; no inference-time filter. (6) Core MLP (512,256,128) byte-for-byte B0; no aux module.
- **Anchor reference**: null (paradigm stream; bar = own batch-0 anchor 83.0, `state/anchors/pure_rl.json`, non-provisional).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none formally flagged; B1 `reopen_candidate: false`) | n/a | n/a | n/a |
| B1 part-7 nominee: "sigma DOWN {0.01,0.02,0.03}" obs-noise sweep | drop | — (stays inside the FALSIFIED range-precision axis; best case relocates one commit threshold, cannot add speed-clearance coupling; batch-2 directive redirects to the reward-objective axis) | iteration_1.md |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | pure_rl / reward shaping (velocity-dependent proximity caution) | Add one fixed `proximity_speed=-2.0` term coupling penalty to (local proximity x forward speed) atop the B0 recipe, to induce density-adaptive braking and lift delta>=0.08 vs anchor 83.0 | filled |
