# Brainstormer Report — Stream `offline_rl`, Batch 2

**Stream**: offline_rl
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist for this stream)

## Slot
- **Category**: critic-side constraint formulation — reward-scale (RS-LN) on IQL, gated behind a value-statistics checkpoint-selection fix.
- **Motivation** (kkanbu, verbatim): "B1 told me cleanly what the bottleneck is NOT — actor width washed out. The critic is corrupt: Q-inflation 281/248/488 against a +10 sparse reward, sign-flips, a negative selected-step q_mean on seed 2. That's not noise, that's a recipe producing a brittle critic. But I refuse to read a critic knob through a contaminated lens — the best_step↔0.16-tail correlation of −0.99 means the B1 tail signal is mostly a checkpoint-timing artifact, not mechanism. So the precondition comes first, non-negotiable: replace value-magnitude best-step selection with a scale-invariant value-statistics filter (pin the step minimizing normalized avg-Q + Q-variance over the final iterations, applied identically across seeds). I count the confound-removal + the single lever as ONE axis: the filter is a measurement precondition, not a second treatment — without it the lever read is uninterpretable."
- **Concrete config** (kkanbu, verbatim): "IQL, restore-continuation on the B1-compliant (512,256,128) core, use_layer_norm=True already on. FROZEN at B0/B1: expectile 0.7, temp 3.0, lr 3e-4 cosine, batch 256, 600k steps, dataset (no regenerate), the +10 sparse goal magnitude, dense-distance + collision shaping weights. DIFFERS: (a) checkpoint selection switches to the scale-invariant Q-statistics filter; (b) ONE axis swept — c_reward ∈ {1 (control), 10, 100}, a pure multiplier on the assembled reward signal, NOT a change to the +10 goal magnitude. Crucially the filter criterion must be normalized so reward-scale's Q-magnitude change doesn't re-confound the cross-seed step-pin. I hold expectile tau OUT deliberately — it's non-monotone here." Single-axis attribution: kkanbu counts the checkpoint-selection fix + the reward-scale sweep as ONE axis (the filter is a measurement precondition, not a second treatment).
- **Expected outcome** (kkanbu, verbatim): "I expect c_reward=100 + LN to drive NTK-dissimilarity → downward extrapolation of inflated OOD Q, so Q-inflation should collapse from the 281–488 range toward the ~+10 reward scale and the cross-step sign-flips should vanish. THAT is the result I actually care about. Downstream I'd expect the d=0.16 tail to rise meaningfully — call it +6–10pp on the tail mean (39.84 → high-40s) — with composite clearing the CI upper of 65.94, because the sparse-reward regime is where reward-scale wins biggest in the literature. But a score I can't explain mechanistically isn't a real result to me, so the tail lift only counts if it co-occurs with shrinking trapping: sub-1 path-stretch moving toward 1, and the ~86° heading-misalignment shrinking."
- **Expected falsification** (kkanbu, verbatim): "Hypothesis (reward-scale stabilizes the IQL critic and that stabilization is what closes the OOD tail) about stream offline_rl is FALSIFIED if, under the scale-invariant checkpoint filter, the d=0.16 tail does not rise by ≥~+5pp AND the trapping signature does not shrink (path-stretch does not move toward ≥1 and heading-misalignment does not drop below ~1.5 rad) — even if Q-inflation falls, a tail that doesn't move means the corrupt critic was never the tail's cause."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in iteration_1.md). Key items: (4) the checkpoint-selection change is model selection (which training step to evaluate), NOT a change to the immutable six-density sweep / composite weighting; (8) c_reward is a single fixed scalar applied uniformly to every transition for the whole run — it does not vary across training steps, so it is not curriculum; δ=0.04, room, obstacle params, and goal distribution stay fixed within a run, and §5 explicitly permits reward-structure changes between runs. No violation flagged; no revision needed.
- **Anchor reference**: null (paradigm stream — per ADR 0009, offline_rl is a paradigm stream and takes no anchor_reference; the comparison bar is its own anchor offline_rl-B0 = 62.98, CI upper 65.94).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | — | — | — |

No reopen candidates: the only prior batch (batch_1, card B1) has `reopen_candidate: false`; batch_0 is the human-seeded anchor.

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | critic-side constraint formulation (reward-scale RS-LN on IQL) | Sweep c_reward ∈ {1,10,100} as a pure reward multiplier on the B1-compliant IQL core (all else B0/B1-frozen), gated behind a scale-invariant value-statistics (avg-Q + Q-variance) checkpoint-selection fix counted as ONE axis; expect OOD-Q inflation (281–488) to collapse toward ~+10, lifting the d=0.16 tail +6–10pp with the trapping signature shrinking | filled |
