# Iteration 1 — Stream `pure_rl`, Batch 1

> NOTE: a prior dispatch recorded kkanbu UNREACHABLE (MCP not attached to that
> invocation). This re-fire reuses `summary_so_far.md` verbatim; kkanbu is now
> reachable (profile `scientist`, per project.yaml / ADR 0014). Iterations below
> are the live consult.

## Prompt to kkanbu
Full staged context delivered verbatim: `summary_so_far.md` (websearch steer
toward invariance-family PRIMARY + raise-entropy_cost STRONG-SECONDARY; §12.1
pure_rl anchors; B0 recipe `rl_config`={entropy_cost 0.000172, learning_rate
0.000846, discounting 0.9908, gae_lambda 0.9359, batch_size 10240, unroll_length
20, num_timesteps 5e8}; anchor 83.0, per-density 100/100/96/87/69/73) + the §4.5
immutables block (8 items) verbatim + the §12.1 pure_rl tailored question:
"Propose one experiment ... MODIFY the B0 PPO recipe SINGLE-AXIS (mutate the real
rl_config — attribution discipline) to beat the 83.0 anchor, targeting OOD
δ∈{0.08,0.12,0.16}. Return category / motivation / concrete config / expected
outcome / expected_falsification. 1+2 seed staging applies. Skip rule if dry."

## kkanbu response (verbatim)
Category: entropy-regularization (raise entropy_cost, single-axis).

Motivation: I have to respect the no-curriculum immutable, which kills the
cleanest version of the invariance family — I can't re-import density variety
through the side door without it bleeding into a curriculum argument, and
obstacle-placement randomization at fixed δ is exactly the kind of move that an
auditor could read as smuggling variety in. So for THIS single-axis slot, I want
the lever whose mechanism is most isolable and most defensibly curriculum-free.
Raising entropy_cost is an optimization-side schedule — explicitly permitted by
immutable 8 — and it's a true one-knob A/B. The B0 entropy_cost=0.000172 is
conspicuously low, and the field consensus (1904.08129) is that the PPO
train-test generalization gap widens precisely when entropy regularization is
starved. A policy that collapses to a near-deterministic mode trained at δ=0.04
will be brittle exactly where the action distribution needed to be wider — the
denser fields where more obstacle configurations demand exploratory, less
overfit behavior. That's the OOD survivor population I need to lift. It's the
coarser instrument, yes, but coarse-and-isolable beats sharp-and-confounded when
the whole point is a clean mechanistic attribution I can actually explain.

Concrete config: rl_config.entropy_cost: 0.000172 → 0.001 (roughly a 6× raise,
one order toward the regime the literature treats as non-starved). EVERYTHING
else held at B0 — learning_rate 0.000846, discounting 0.9908, gae_lambda 0.9359,
batch_size 10240, unroll_length 20, num_timesteps 5e8, same
restore_checkpoint_path, k, architecture, reward weights, training δ=0.04.
Single-axis: one field, entropy_cost.

Expected outcome: I expect the lift to concentrate in the OOD tail
δ∈{0.08,0.12,0.16}, where B0 sits at 87/69/73, not in the saturated
δ∈{0.02,0.04,0.06} (100/100/96). Mechanistically: more entropy → less
mode-collapse onto the δ=0.04 obstacle statistics → a wider, less overfit action
distribution that survives denser configurations. Given the composite weights
1.5/2.0/2.5 there, even a modest +5–8 success at δ=0.12 and δ=0.16 should move
the weighted composite from 83.0 to roughly 85–87. I'd call ~+2 composite or
better, driven by the heaviest-weighted densities, genuinely interesting. But I
care more that I can explain it than that the number moves — if it lifts the
tail, that's evidence the gap was an exploration/overfit problem; if it lifts
everywhere uniformly or hurts the near densities, the mechanism story is wrong
and I want to know that.

Expected falsification: [response truncated at max_tokens — completed in
iterations 2–4 below.]

## Status
- Slot covered: yes (proposal authored; falsification clause completed in iter 4)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed)
- Extra context kkanbu requested: none
