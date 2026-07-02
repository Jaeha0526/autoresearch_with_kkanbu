# summary_so_far — Stream `d11`, Batch 1

## Stream role

`d11` is a **tuning stream** (`class: tuning`, `specificity: tuning_within_constraint`
per `project.yaml` streams[10]). It runs in parallel with its sibling `d10` from
t=0. Per `program.md §5` ("Tuning defined by negation") and §12.7:

> "No new losses, no new paradigms, no architectural changes. Network core
> immutable. Any other hyperparameter is fair."

**Batch-1 grinds a fixed baseline paradigm assigned upfront** by the brainstormer
(a runnable default config in `src/navigation`). Later batches re-target the
current champion. `d10` and `d11` may share a target or diverge; the orchestrator
prefers `d11` pick a **different** baseline paradigm than `d10` to broaden coverage.
The immutable core MLP is `(512, 256, 128)` (`project.yaml immutables`). Eval
pipeline is also immutable here — no local "eval bug" carveout (§12.7).

## Current state relevant to this stream

`experiment_cards/d11/` is empty — no prior d11 cards. There is **no `state/anchors/d11.json`**;
d11's batch-1 anchor is whichever paradigm B0 the brainstormer assigns as the
tuning target. The five paradigm B0 anchors (the candidate targets), read from
`state/anchors/*.json`, WEIGHTED composite (`composite_weighted`, ADR 0003):

| Paradigm | Composite | CI | seeds | d0.04 | d0.12 | d0.16 |
|---|---|---|---|---|---|---|
| `privileged_rl` | **85.83** | single-seed | 2024 | 99 | 89 | 64 |
| `pure_rl` | 83.00 | single-seed | 2024 | 96 | 69 | 73 |
| `pil_control` | 78.72 | single-seed | 2024 | 92 | 70 | 62 |
| `pil_trajectory` | 63.39 | single-seed | 2024 | 77 | 48 | 45 |
| `offline_rl` | 62.98 | [60.44, 65.94] | 1,7,42 | 93 | 45 | 35 |

(Source: `state/anchors/{privileged_rl,pure_rl,pil_control,pil_trajectory,offline_rl}.json`.)
**Within-CI caveat**: only `offline_rl` has a real CI ([60.44, 65.94] ~= +/-2.75pp);
a tuned d11 claim inside that band is seed noise, not improvement. The four
single-seed anchors carry the +/-0.3pp determinism floor only after det-flags, so
treat sub-2pp gains there as suspect until multi-seed (§4.4 staging).

## Dominant failure mechanism (cross-paradigm, from anchors)

Every paradigm holds in-distribution (d<=0.04 ~= 92-99%) and **collapses out-of-distribution**.
The composite is OOD-weighted (d0.12 x2.0, d0.16 x2.5, divisor 9.0), so the
d0.12/d0.16 cliff dominates the score. `offline_rl` collapses hardest (93->35),
`pil_trajectory` is weak everywhere, and even `privileged_rl` drops 89->64 at d0.16.
`pure_rl` (PPO) is the lone anomaly: its d0.16 (73) is HIGHER than its d0.12 (69) —
a non-monotonic OOD curve. The tuning question is therefore: **which hyperparameters
(LR/schedule/warmup, batch size, entropy/exploration, weight decay/dropout,
expectile/temperature, demo sampling, normalization, action-history k, MAF/lookahead)
buy density-OOD survival without overfitting to the training density 0.04?**

## Relevant prior websearch reports

None. This is batch 1; `websearches/d11/batch_0/` does not exist (batch 0 was a
human-seeded anchor batch with no websearch). No `d10` websearch is readable yet
(parallel launch).

## Known open questions

- For a given target paradigm, which optimization-side knob most improves OOD
  survival vs in-distribution fit (the bias-variance / overfit-to-d0.04 axis)?
- Regularization (weight decay/dropout/label smoothing for BC) vs schedule-side
  changes (LR/warmup/entropy) — which generalizes OOD better, and which confounds
  attribution least under a single-density control?
- Is one paradigm more *tunable* for OOD robustness than another, to inform d11's
  target choice (and divergence from d10)?
