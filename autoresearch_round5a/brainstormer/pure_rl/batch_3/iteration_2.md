# Iteration 2 — Stream `pure_rl`, Batch 3 (neutral clarification: §5 #8 legality + null arm)

## Prompt to kkanbu (verbatim)
Your previous answer was cut off mid-sentence at "The enter-slow prior is legal n...". Two short confirmations to close the design cleanly:

1. §5 immutable #8 (no curriculum): "The training-time obstacle density (δ=0.04), room size, obstacle generation parameters, reward weights, and goal distribution must not vary across training steps within a single run. Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy) are NOT curriculum and are permitted." In your B3 design, is the enter-slow shaping term FIXED across all training steps within a run — i.e. a_meas is measured ONCE up front, v_enter is a fixed function of range, and the swept multiplier m is a per-run constant (not ramped/scheduled across steps), with training density held at δ=0.04 throughout — so the prior does not constitute curriculum? Please confirm or correct.

2. The null arm: confirm the matched 3-seed control is m=0.0 (enter-slow term present in the reward with zero coefficient, reducing exactly to the B0 recipe), and that the 1+2 seed staging runs the m-pilot on seed 1 then carries the winning m plus the m=0.0 null to seeds 2+3.

Answer only these two; do not restate the full proposal.

## kkanbu response (verbatim)
1. Confirmed. The enter-slow term is fixed across all training steps within a run. a_meas — the loco controller's absorbable decel budget — is measured once up front and frozen; v_enter is a fixed function of range with no step-dependence; and the swept multiplier m is a per-run constant, not ramped or scheduled across steps. Training density stays pinned at δ=0.04 throughout, with room size, obstacle params, reward weights, and goal distribution all held constant. Nothing about the environment distribution varies across training steps, so this is a fixed shaping prior, not curriculum — it's exactly the kind of design constraint I lean on so that surviving generalization can't be explained away by 'it saw a schedule.' The whole point of holding the distribution fixed is to keep the control clean.

2. Confirmed. The matched 3-seed control is m=0.0 — the enter-slow term is present in the reward with a zero coefficient, so it reduces exactly to the B0 recipe with no code-path difference beyond the multiplier. And the staging is as you state: the m-pilot runs on seed 1, then I carry the winning m plus the m=0.0 null forward to seeds 2 and 3. The matched null is what lets me attribute any per-density movement to m itself rather than to seed luck or restore-continuation drift.

(graph confidence 0.64, llm_confidence 0.78, flagged=false)

## Status
- Slot covered: yes (proposal complete + §5-legality fully confirmed)
- Skipped this turn: no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none
- Immutables self-check: all 8 clear (see report.md). #2 (loco frozen) + #8 (no curriculum) explicitly confirmed by kkanbu.
