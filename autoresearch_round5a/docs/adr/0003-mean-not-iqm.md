# ADR 0003: Report mean ± stratified percentile bootstrap CI (drop IQM)

## Status

Accepted — 2026-05-28

> **Amended 2026-06-27 (weighted-composite migration):** this ADR's "mean not IQM"
> decision governs each **density's** central tendency (mean over seeds/episodes) and
> carries forward unchanged. The **cross-density composite** is a WEIGHTED aggregate
> (program.md §2; weights 1/1/1/1.5/2/2.5, denom 9.0) — never a plain mean across
> densities — and the anchor key is now `composite_weighted` (the `composite_mean` key
> in the bullet below is retired). The plain unweighted mean is misleading (it
> under-weights the hard high-density regime) and is no longer computed anywhere.

## Context

R3 and R4 used IQM (interquartile mean) following Agarwal et al. 2021 ("Deep RL at the Edge of the Statistical Precipice"), which became the modern RL reporting standard. R5 inherited this convention.

Three problems surfaced during grilling:

1. **IQM at n=3 ≡ median (mathematically).** IQM trims 25% from each tail. With 3 seeds, 25% of 3 ≈ 1, so you drop one from each end and keep just the middle value. Calling the result "IQM" is technically misleading — you're computing median dressed up in IQM language.

2. **Implementation bug**: `experiment-initial-analyzer.md` §107 said "use `scipy.stats.iqr` or compute as the trimmed mean." `scipy.stats.iqr` computes the interquartile **range** (Q3 − Q1), a scalar variability measure, not a point estimate. This bug would have produced silently-wrong reports.

3. **Agarwal et al. themselves recommend mean for low-N.** The IQM recommendation is calibrated for the high-N regime common in Atari benchmarks (10+ seeds, dozens of tasks). For the low-N research regime (n=3), the same paper recommends mean + stratified percentile bootstrap CI.

R5 runs 3 seeds per experiment (staged 1+2 per ADR 0004) for budget reasons — bumping to n=5 would cost ~67% more compute (132 → 220 runs across 44 experiments).

## Decision

Switch every R5 reporting site from IQM to **mean ± stratified percentile bootstrap 95% CI**. Specifically:
- Replace `composite_iqm` keys in `state/anchors/{stream}.json` with `composite_mean`
- Replace "IQM" language across program.md, anchor-related text, experiment-initial-analyzer, maintainer, websearcher (12 sites flagged by audit)
- Always publish per-seed values alongside the aggregate, so readers can compute any statistic they prefer (median, range, etc.)
- Fix the `scipy.stats.iqr` bug — use `scipy.stats.bootstrap` or a hand-rolled stratified percentile bootstrap

Keep "stratified percentile bootstrap" as the CI method — it's sound for any point estimate.

Keep FAIL-on-missing-seed for anchor calibration: 2-of-3 anchors don't get computed; the slot blocks.

## Consequences

- ✅ Reporting is honest about what n=3 statistics can claim
- ✅ Uses all 3 seeds instead of throwing away 2/3 (degenerate IQM)
- ✅ Aligns with Agarwal et al.'s actual low-N recommendation
- ✅ Per-seed transparency lets reviewers recompute any preferred statistic
- ❌ Departs from the "RL papers use IQM" surface convention — reviewers may ask "why mean?" (answer: see this ADR)
- ❌ Mean is more sensitive to outliers than IQM/median at higher N. Mitigated at n=3 by the staged 1+2 protocol filtering out crashed seed-1s before seeds 2+3 launch.
- ❌ One-time cleanup cost: ~12 site rewrites across subagents

## Alternatives considered

- **Keep IQM, fix only the scipy bug**: rejected — IQM(n=3) is technically misleading; preserves a convention that doesn't match the math.
- **Bump to n=5 seeds**: rejected — ~67% compute cost increase across 44 experiments is out of budget.
- **Switch only anchor-calibrator**: rejected — internally inconsistent; comparing mean-anchor to IQM-experiment is apples-to-oranges.
- **Report both mean and IQM**: rejected — over-engineering; per-seed values already give readers raw material.
