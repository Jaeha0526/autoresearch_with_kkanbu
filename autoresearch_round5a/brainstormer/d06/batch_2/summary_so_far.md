# Summary So Far — Brainstormer, Stream `d06`, Batch 2

## 1. This stream-batch's websearch findings
(`autoresearch_round5a/websearches/d06/batch_2/report.md`, 3 searches + 2 deep-fetches)
- **kkanbu's websearch pick PIVOTED from architecture to the training scheme.** The prescribed B2 slot is a **single-coefficient closing-speed / inverse-TTC reward penalty** on the restore recipe, everything else held fixed, swept as ONE scalar (piloted; no literature constant) — a disambiguating CONTROL, not a both-branches bet (report.md "For the brainstormer").
- **Strongest field grounding**: "Don't Freeze, Don't Crash" (2603.06729, 2026) — a scheme-only closing-speed penalty + potential shaping that extends the density operating range past training and fixes the collision-vs-freezing tradeoff. Its failure signature is claimed to match d06-B1's collision tail (iteration_1 Term 3, STRONG HIT).
- **Decisive test kkanbu framed**: if the closing-speed penalty ALONE closes the d0.16 collision tail WITHOUT giving back the low-density bands (0.01/0.02), the d06-B1 tail was velocity-saturation / reactive-commitment, NOT bearing-loss -> the bearing-preserving architecture branch becomes unnecessary.
- **Bearing-preserving attention head**: literature gives only IMPLICIT-direction attention prior art (2310.19670, PointConvFormer 2208.02879); NO paper shows an explicit-bearing soft-argmin head closing an extreme-OOD/clutter TAIL — design candidate, not proven prior art. kkanbu parked it as the fallback the scheme-only result "fails into."
- **Caveat to honor**: the closing-speed penalty is on the RL/restore recipe; verify the chosen d06 recipe actually exposes a per-step velocity/collision reward channel (pure_rl reward block has `collision`, `velocity_smoothness`; an inverse-TTC term is a new shaping coefficient — confirm implementable without touching the immutable core/eval pipeline).

> NOTE: the team-lead dispatch points at a bearing-preserving obstacle encoder (architecture); the websearcher's kkanbu pivoted to a scheme-only closing-speed penalty. These are the SAME two branches d06-B1 part-7 names (architecture-vs-scheme axis). The brainstormer does NOT choose; both framings are surfaced verbatim to kkanbu and kkanbu authors the single slot.

## 2. Project conventions for this stream (program.md 12.6, verbatim)
- "d06-d07: combination / improvement of the paradigm streams. Cross-paradigm hybrids (e.g., offline->online), architectural extensions on top of a paradigm result, or transfer of a paradigm mechanism to another paradigm. Kkanbu picks freely."
- "Because streams run in parallel, batch-1 designs from paradigm priors (blind to siblings); batches 2-4 fold in whatever sibling results have completed."
- 5 immutable (curriculum): "Training distribution is fixed throughout training (no curriculum learning). The training-time obstacle density (d=0.04), room size (30x30 m), obstacle generation parameters, reward weights, and goal distribution must not vary across training steps within a single run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."
- 5 immutable (core MLP): "Network hidden sizes for the core policy MLP: (512, 256, 128). Non-negotiable. Auxiliary modules around the core MLP may have their own dimensionalities — those are free."

## 3. Within-stream prior cards (R5)
- d06-B1 (experiment_cards/d06/batch_1/B1.json) — structural-vs-scheme density-invariance dissection. Status: complete, CORRECTED (eval-scaling bug fixed), 3-seed.
  - Verdict: set-invariant (max+mean pool) PointNet head 71.59 +/- 0.92 vs fixed_vector MLP 79.20 +/- 1.47; paired arm-diff = +7.61 for fixed (CI excludes 0). Architecture-carried-invariance hypothesis FALSIFIED but MODERATE.
  - Where the gap lives: set head MATCHES fixed up to mid-density; loses almost entirely at the extreme d0.16 OOD tail (-17.33, CI excludes 0). OOD-tail sub-composite set 60.39 vs fixed 70.42 (-10.03).
  - Mechanism (part 6, matched-state counterfactual, validation gate passed): CARDINALITY-DISAMBIGUATION failure — the symmetric pool keeps the min-range VALUE but discards WHICH BEARING produced it; harmless for an isolated obstacle, but when multiple obstacles tie for nearest (rare at d0.04, pervasive at d0.16) the head cannot resolve which way to turn -> avoidance steering collapses toward chance -> collides. Steering-not-speed; the over-ceiling-velocity caveat was a buggy-eval leftover, REFUTED in closed loop.
  - part-7 (kkanbu instinct): "the cheapest reliable route to the invariant circuit lives in the TRAINING SCHEME, not the architecture." Names TWO next moves: (a) bearing-preserving permutation-respecting head (attention / soft-argmin / direction-aware pool) as a confirming control — must beat fixed on OOD tail by >=+3 WITHOUT giving back mid-density, guarding against re-introducing order-sensitivity; (b) attack density-invariance through the objective/SCHEME on the SAME fixed-order head — "if the cheap scheme route induces tail competence on the SAME fixed-order head, that's the more important finding."
- fixed_vector head = 79.20 is the established d06 within-stream baseline to beat. d06 has NO state/anchors/d06.json yet; the bar is the anchor_reference threshold.

## 4. Cross-stream R5 cards relevant to this stream
- Light scan: d06-B1 part-7 references the offline->online balanced-replay scheme axis (offline_rl lineage) and the pure_rl backbone. No OTHER stream's part-7 directly attacks d06's d0.16 cardinality-disambiguation constraint. "Don't Freeze, Don't Crash" is a websearch import, not a sibling card. -> effectively none beyond the lineage already in B1.

## 5. Reopen candidates in this stream
- none. (d06-B1 reopen_candidate: false; complete/corrected, not skipped.)

## 6. What is UNKNOWN (the questions kkanbu's B2 proposal must address)
The single open axis d06-B1 named but did NOT build: is the d0.16 OOD-tail deficit best closed by (a) ARCHITECTURE — a bearing-preserving encoder that recovers the nearest-obstacle DIRECTION the symmetric pool discarded, or (b) SCHEME — a closing-speed / inverse-TTC reward penalty (or balanced replay) on the SAME fixed-order head? Specifically:
1. Which single-axis B2 does kkanbu commit to — the bearing-preserving head (team-lead framing, immediate mechanistic falsifier), or the scheme-only closing-speed penalty (websearcher pivot, cheaper disambiguating control)? part-7 instinct was BOTH but, forced to ONE single-axis slot, which?
2. If the bearing-preserving head: which concrete encoder (attention pooling over bearings / soft-argmin angular readout / direction-aware pool), and how does it avoid re-introducing order-sensitivity through the back door?
3. If the scheme penalty: does the chosen d06 recipe expose a per-step velocity/collision reward channel? d06-B1 was a BC student (no online RL reward) — a closing-speed RL penalty requires an RL/restore recipe. Which backbone (pure_rl PPO restore? offline->online?) carries the penalty without touching the immutable core or eval pipeline?
4. Falsifier shape (fixed by team-lead + B1 part-7): the B2 intervention must beat fixed_vector (79.20) on the d0.16 OOD tail by >=+3 WITHOUT giving back the mid-density bands. Confirm kkanbu adopts this and disambiguates reactive-commitment vs bearing-loss as the mechanism.
5. anchor_reference: which 1-2 non-provisional, non-abandoned paradigm streams does the B2 lineage derive from (available: pure_rl 83.00, privileged_rl 85.83, offline_rl 62.98, pil_control 78.72, pil_trajectory 63.39)?
