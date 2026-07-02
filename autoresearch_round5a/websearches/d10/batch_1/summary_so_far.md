# Summary so far — Stream `d10` (tuning), Batch 1

## Stream role and constraint

`d10` is a **tuning** stream (`project.yaml`: `{name: d10, class: tuning,
specificity: tuning_within_constraint}`). Per program.md §5 "Tuning defined by
negation" and §12.7:

> "No new losses, no new paradigms, no architectural changes. Network core
> immutable. Any other hyperparameter is fair."

Batch-1 grinds a **fixed baseline paradigm assigned upfront** by the brainstormer
— a runnable default config in `src/navigation` (e.g.
`pure_rl/training_config.py` or the IQL CLI defaults). It anchors to that
paradigm's batch-0 B0 card. Later batches re-target the current champion; batch-1
is paradigm-fixed. kkanbu picks the target paradigm. Immutables bounding the
search (§5): LIDAR-only perception; frozen locomotion; core MLP `(512,256,128)`;
env `Go1NavigationForestEnvV5`, 30×30 m, training δ=0.04; **training distribution
fixed (no curriculum)** — but optimization schedules (LR, warmup, batch size,
exploration noise / entropy coefficient) are explicitly permitted and are exactly
the legal tuning surface.

## Candidate baselines and their batch-0 anchors (weighted composite, ADR 0003)

Re-derived from `state/anchors/*.json` (composite_weighted; six-density weights
[1,1,1,1.5,2,2.5], divisor 9). Per-density mean success %:

| Paradigm | composite_w | 0.01 | 0.02 | 0.04 | 0.08 | 0.12 | 0.16 | seeds |
|---|---|---|---|---|---|---|---|---|
| privileged_rl | 85.83 | 99 | 100 | 99 | 91 | 89 | 64 | single (2024) |
| pure_rl | 83.00 | 100 | 100 | 96 | 87 | 69 | 73 | single (2024) |
| pil_control | 78.72 | 99 | 98 | 92 | 83 | 70 | 62 | single |
| pil_trajectory | 63.39 | 98 | 94 | 77 | 62 | 48 | 45 | single |
| offline_rl | 62.98 [60.4,65.9] | 99 | 98 | 93 | 67 | 45 | 35 | 3-seed |

The two §12.7-named runnable defaults are `pure_rl`
(`pure_rl/training_config.py`, composite **83.0**, single-seed point estimate, no
CI) and `offline_rl`/IQL (composite **62.98**, the only 3-seed anchor, CI ±~2.5).
Any tuned result inside a single-seed anchor value is within seed noise; with no
CI below it, even a sizeable delta needs seeds 2+3 to claim improvement.

## Dominant failure mechanism (shared across candidates)

Every paradigm holds ≥92% at training density (δ≤0.04) and **collapses at OOD
high density**. Steepest at δ=0.12→0.16: pure_rl 69→73, offline_rl 45→35,
pil_control 70→62, pil_trajectory 48→45. The d10 tuning question is therefore
narrow: *which optimization-schedule knobs (LR magnitude/schedule, warmup, batch
size, PPO entropy / exploration-noise schedule, trust-region clip, grad-norm)
shift density-OOD survival UP at δ≥0.08 without touching the training
distribution?* B0 cards have no parts-6/7 mechanism text (batch-0 anchors only),
so this read is from the per-density anchor curves, not a prior mechanism
analysis.

## Relevant prior websearch reports

N=1 → I look at `websearches/d10/batch_0/`: **none exists** (d10 has no batch-0).
No prior d10 websearch to carry forward.

## Known open questions

- pure-RL/PPO target: do entropy-coefficient schedules, larger minibatch / more
  epochs, KL-target trust-region tuning, or wider exploration noise (at fixed
  training-δ) improve high-density generalization, or only δ=0.04?
- IQL target: does expectile/temperature tuning, TD3+BC-style `bc_alpha`, or
  value-ensemble / N-step tuning move δ≥0.08 survival without touching the loss
  family?
- Is there published evidence any single optimization knob (LR decay/warmup,
  batch size, entropy) specifically improves **OOD / distribution-shift
  robustness** rather than in-distribution return? That is the signal needed to
  justify a tuning slot as *genuine* (program.md §1) vs local-optimum grinding.
