# Brainstormer Report — Stream `d11`, Batch 1

**Stream**: d11
**Batch**: 1
**Total iterations**: 2 (iteration 1 = prior tool-unavailability BLOCK record; iteration 2 = first real kkanbu consult after re-fire)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in stream)

> Re-fire note: the prior dispatch BLOCKED because the kkanbu MCP tools were not in
> the subagent registry (see `iteration_1.md`). On re-fire the tools were exposed;
> profile verified = `scientist` (== `${KKANBU_PROFILE}` default, ADR 0014) before the
> first call; all calls `learn=False`, single session_id `84e6acc2-49c7-4a31-9d7c-383aa1680a79`.

## Slot
- **Target paradigm**: `privileged_rl` (re-targeted off `pure_rl` per the orchestrator broaden-coverage correction — d10 already took pure_rl/PPO-entropy)
- **Category**: discounting-horizon-tuning
- **Motivation** (kkanbu, verbatim): "privileged_rl is the strongest paradigm at 85.83, but it has one clean, mechanistically interpretable failure: a steep cliff at d0.16 (89→64). … a very aggressive discounting (0.9951, effective horizon ~200 steps) makes the value estimate reward long-horizon paths that the actor learned to thread at low density. At d0.16 those long horizons get cluttered and the far-sighted value signal becomes brittle. I want to test whether shortening the effective horizon trades a sliver of in-distribution score for a more robust, locally-reactive policy that holds up in the dense OOD tail. One knob, clean A/B, and I can explain the prediction mechanistically — which is the only kind of result I count as real."
- **Concrete config** (kkanbu, verbatim): "change discounting from 0.9951 (effective horizon ~204 steps) to 0.985 (effective horizon ~67 steps). Everything else held exactly at privileged_rl-B0: entropy_cost 0.0112, learning_rate 0.0005, gae_lambda 0.9542, batch_size 6400, unroll_length 25, num_timesteps 5e8, same restore-continuation. Single knob." (Single A/B on `discounting` only, mutating the REAL privileged_rl-B0 recipe.)
- **Expected outcome** (kkanbu, verbatim): "the OOD tail metric (d0.16, and to a lesser extent d0.12) should move UP by at least +5 absolute (d0.16 from 64 toward ~70+) … I expect a small in-distribution cost (d0.01–d0.04 may dip 0–2 points). Net composite: … roughly flat-to-slightly-positive vs 85.83, but the result I actually care about is the SHAPE of the per-density curve flattening at the high end."
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that privileged_rl's d0.16 cliff is driven by over-long effective horizon is FALSIFIED if shortening discounting to 0.985 does not raise the d0.16 per-density success by at least +5 absolute (and instead leaves it within noise of 64 or lowers it)."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in `iteration_2.md`). Key item 8 (no curriculum): γ is a constant optimization-side hyperparameter, not a training-distribution schedule; δ=0.04, room, obstacle params, reward weights, goal distribution stay fixed across training steps. No flags raised.
- **Anchor reference**: `"privileged_rl-B0"` (d10/d11 tuning policy, ADR 0009/0012: batch-1 references the assigned paradigm's batch-0 card; bar = `state/anchors/privileged_rl.json` composite 85.83, per-density d0.16=64).
- **Source iteration**: [iteration_2.md](iteration_2.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not skipped — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | discounting-horizon-tuning | privileged_rl single-knob A/B: discounting 0.9951→0.985 (shorten effective horizon ~204→~67 steps) to lift the d0.16 OOD cliff (≥+5) at small in-dist cost; anchor privileged_rl-B0 (85.83) | filled |
