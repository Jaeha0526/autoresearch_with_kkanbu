# Brainstormer Report — Stream `d10`, Batch 1

**Stream**: d10 (tuning within constraint)
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none existed — first batch of the stream)

> Re-fire note: an earlier dispatch could not reach the kkanbu MCP (tool not
> mounted in that subagent context) and recorded a no-fill. This re-fire reached
> kkanbu (active profile `scientist` = `${KKANBU_PROFILE}`), the consult completed
> in one turn, and the slot is filled. All kkanbu calls used `learn=False` and a
> single session_id (`ce6db800-4fc9-41d3-9c94-db28afbd7ca0`).

## Slot
- **Category**: single-axis optimization-schedule tune — PPO entropy-coefficient magnitude.
- **Motivation** (kkanbu, verbatim): "B0's entropy_cost=0.000172 is essentially zero, so the
  policy has almost no incentive to keep exploring, and my whole research instinct says the
  OOD shoulder (δ=0.12→0.16, 69→73) is exactly where a too-greedy, density-memorizing policy
  shows its seams. Higher training-time entropy is the cheapest, most-attributable lever that
  could push the policy toward a genuinely density-invariant decision circuit rather than one
  that's just overfit to δ=0.04." Single clean A/B chosen deliberately: "entropy ALONE, no
  co-varying the trust-region clip. If I touched clip too I'd never know which knob moved the
  shoulder."
- **Concrete config** (kkanbu, verbatim): "keep every other knob at B0 (LR=0.000846,
  disc=0.9908, gae_lambda=0.9359, batch=10240, unroll=20, timesteps=5e8). Change one thing:
  entropy_cost from 0.000172 → 0.005 held constant for the run (roughly a 30× raise to a
  still-modest absolute level; constant, not annealed, so the lever is one number and fully
  attributable). Apply it as a restore-continuation from the SAME ...014959 checkpoint B0
  used — that's the most attributable design, since the only delta from the anchor is the
  entropy coefficient on the continuation phase, not a fresh-init confound." (Restore
  checkpoint = `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`.)
- **Expected outcome** (kkanbu, verbatim): "the OOD shoulder densities (δ=0.12 and 0.16)
  should move up — I'd expect the composite to clear ~85+ vs the 83.0 anchor, with the 0.12
  band (the weak point at 69) gaining the most... The in-distribution bands (0.01–0.04,
  already 96–100) I expect to be roughly flat or trade a point or two of late-training
  variance." Caveat kkanbu flagged for analysis: watch per-density shape, not just composite,
  to distinguish genuine invariance from "broader state-space coverage" (the coverage-in-
  disguise / Chollet worry).
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that raising PPO entropy_cost
  induces a more density-invariant circuit is FALSIFIED if the δ=0.12 and δ=0.16 success bands
  do not rise by at least ~+4 points over the pure_rl-B0 anchor (69→73) under the 1+2 seed
  staging."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item
  in `iteration_1.md`): only `entropy_cost` changes (constant 0.000172→0.005), so perception
  (LIDAR V5 75D), locomotion (frozen), env fundamentals, eval pipeline, training-data scale
  (on-policy, num_timesteps=5e8 unchanged), core MLP (512,256,128), and env (V5 restore-
  continuation) are all untouched; entropy_cost is an explicitly-permitted optimization knob
  held CONSTANT (not a density schedule) with δ=0.04/room/reward/goal fixed across steps → no
  curriculum.
- **Anchor reference**: `"pure_rl-B0"` (d10 batch-1 tuning target = pure_rl, assigned upfront;
  numeric bar = `state/anchors/pure_rl.json`, composite_weighted 83.0).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — first batch of stream) | — | — | — |

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | single-axis optimization-schedule tune | Raise PPO entropy_cost 0.000172→0.005 (constant), all other B0 knobs fixed, restore-continuation from the same ...014959 checkpoint; target the δ=0.12/0.16 OOD shoulder; composite ≥~85 vs anchor 83.0 | filled |
