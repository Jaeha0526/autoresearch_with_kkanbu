# Iteration 2 — Stream `d06`, Batch 1

## Prompt to kkanbu
Neutral immutables-compliance check on your proposed config (not a quality judgment — a hard-constraint clarification required by program.md 5).

Your 2x2 includes an "offline->online with balanced replay graded toward delta>0.04" cell. program.md 5 immutable #8 (No curriculum) states verbatim: "training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run." It also clarifies: "Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted."

The question: in the offline->online cell, does the ONLINE phase collect rollouts (or train) at obstacle densities OTHER than delta=0.04 (i.e. "graded toward delta>0.04" means the environment is run at higher densities)? If yes, that varies the training-time obstacle density across the run and would violate immutable #8 (curriculum). If the "balanced replay graded toward delta>0.04" instead only RE-WEIGHTS / re-samples data that was all collected at the fixed delta=0.04 environment (the natural high-clutter LIDAR returns that already occur at delta=0.04), then it is replay re-weighting and is permitted.

Please confirm which it is, and if needed revise the offline->online cell so the training-time environment density stays fixed at delta=0.04 throughout the run (no density schedule, no rollouts at delta>0.04). The set-invariant-head axis and everything else stays as you specified. Restate the corrected config for that cell only.

## kkanbu response
Good catch, and let me be unambiguous: it's re-weighting, not a density schedule. The whole point of my single-density control is that training stays pinned at delta=0.04 — that's what strips away the 'it just saw enough variety' explanation, so any surviving generalization has to come from a genuinely learned invariant and not from coverage. If the online phase were rolling out at delta>0.04, I'd be smuggling OOD coverage in through the back door and contaminating the very thing I'm trying to isolate. That would defeat the experiment, not just the immutable.

So the corrected cell, stated for that cell only: the online phase collects ALL rollouts at the fixed training density delta=0.04 — no density schedule, no rollouts at delta>0.04. 'Balanced replay graded toward delta>0.04' is corrected to mean replay re-weighting over data collected entirely at delta=0.04: we up-weight / re-sample the naturally high-clutter LIDAR returns that already occur at delta=0.04 (the tail of the within-density clutter distribution), nothing more. No environment is ever run above delta=0.04. The set-invariant-head axis and everything else stays exactly as I specified. This is squarely compliant with immutable #8 — it's data re-weighting on a fixed-density environment, which is the same family as an optimization-side schedule, not a curriculum over the world.

(confidence: graph 0.812 / llm 0.86; flagged: false)

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none
- Immutables self-check flag RESOLVED: immutable #8 (No curriculum) — kkanbu confirmed the offline->online cell collects ALL online rollouts at the fixed delta=0.04 and "graded toward delta>0.04" is replay re-weighting over fixed-density data (the within-density high-clutter tail), no environment ever run above delta=0.04. Compliant.
