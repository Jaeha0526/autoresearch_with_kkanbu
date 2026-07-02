# Brainstormer Report — Stream `pil_trajectory`, Batch 1

**Stream**: pil_trajectory
**Batch**: 1
**Total iterations**: 3
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: action-history-single-axis (k=0→k=1)
- **Motivation**: "Disambiguate whether trajectory-mode's dense-tier collapse is memoryless decision-oscillation (curable by k=1, per §13.6) or an irreducible sparse-waypoint reactivity deficit (Sphinx, NOT curable). The anchor is k=0, so this single mutation gets its matched control for free." kkanbu frames the value not as the score but as the mechanistic distinction: if k=1 fails to recover the dense tiers, that resistance is itself the signal that the weakness is waypoint-action reactivity, not memorylessness.
- **Concrete config**: Single axis vs the ACTUAL B0 recipe — `action_history_len = 0 → 1`, taking obs `66D → 75D` (sliced from the canonical k=3/75D bundle, no re-collection; `TrajectoryPolicyNetwork`'s input layer auto-adapts). **Identical to B0:** algorithm=bc_trajectory, env=Go1NavigationForestEnvV5, policy_type=trajectory, trajectory_horizon=10, output_dimension=20, trajectory_scale=5.0, core MLP [512,256,128]+LIDAR attention, lr 1e-3 CONSTANT, batch 1024, seed 42, warmup 0, min_lr_ratio 0.01, patience 20, early-stopping on, no lidar_augment, no aux proximity, restore=null. kkanbu explicitly instructs: keep eval `lookahead_index` consistent with training and do NOT also touch lookahead this run — that would break single-axis attribution. The k=0-vs-k=1 confound is reconciled into ONE clean mutation: the 63.39 anchor (k=0) IS the matched control, so no second control run is needed.
- **Expected outcome**: "If memorylessness is the bottleneck, the dense tiers move most — I'd expect 0.08/0.12/0.16 to gain roughly +5 to +12 points each ... with the sparse tiers (0.01/0.02) essentially flat since they were never oscillation-limited. Composite should clear ~68-72 vs 63.39. The low tiers staying flat while dense tiers move is itself the diagnostic shape that tells me it's a memory effect and not a global capacity bump."
- **Expected falsification**: "Hypothesis H — that one step of action history (action_history_len 0→1, 66D→75D) gives the pil_trajectory student waypoint-reactive temporal context that breaks the memoryless ceiling — about stream pil_trajectory is FALSIFIED if the mean dense-tier composite (the 0.08/0.12/0.16 success rates, currently 62/48/45) does not rise by at least +5 points absolute over the 63.39 B0 anchor's dense-tier mean, with the gain concentrated in the 0.12 and 0.16 tiers rather than spread flat across all densities." (kkanbu's words, iteration 3.)
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR only: action history = base-vel + prior waypoint actions, no new perception modality — OK. (2) Locomotion frozen: BC trajectory student trains the policy head only, no gradients into the loco checkpoint — OK. (3) Env fundamentals fixed: env unchanged, no physics/room/obstacle-gen edit — OK. (4) Eval pipeline fixed: six-density sweep + fixed composite weighting retained; evaluator auto-derives action_history_len from obs width — OK. (5) Training-data scale fixed: sliced from the existing canonical k=3/75D bundle, no re-collection, no 10× scale-up — OK. (6) Core MLP (512,256,128) immutable: core MLP + LIDAR attention retained verbatim; only the input layer auto-adapts 66D→75D (input layer ≠ core MLP) — OK. (7) Env = Go1NavigationForestEnvV5: unchanged — OK. (8) No curriculum: trains at fixed δ=0.04 with constant lr, no density/room/reward schedule across training steps — OK.
- **Anchor reference**: null. Paradigm stream — kkanbu confirmed in iteration 2: "If you're genuinely asking me to confirm null for an actual pil_trajectory paradigm slot, then yes, null is correct there." (Matches ADR 0009 paradigm-stream policy.)
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal); [iteration_3.md](iteration_3.md) (corrected falsification clause). Drift recorded in [iteration_2.md](iteration_2.md).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | action-history-single-axis (k=0→k=1) | Mutate B0's `action_history_len` 0→1 (obs 66D→75D, all else identical), scored against the 63.39 anchor whose k=0 serves as the matched control; test whether one step of memory recovers the dense tiers (0.08/0.12/0.16) or exposes an irreducible sparse-waypoint reactivity deficit. | filled |
