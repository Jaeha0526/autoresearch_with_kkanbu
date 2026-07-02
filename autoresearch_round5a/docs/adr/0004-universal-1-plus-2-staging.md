# ADR 0004: Universal 1+2 seed staging; eliminate anchor-calibrator subagent

## Status

Accepted — 2026-05-28

> **Amended 2026-06-03 by ADR 0012 (phases removed):** the universal 1+2
> staging decision itself is unchanged; the anchor-calibration special case
> is re-keyed from "phase-1 batch-1 streams 1-5" to "the 5 paradigm streams,
> batch-1."

## Context

R4 used two seed protocols:
1. **Phase-1 batch-1 (anchor calibration)**: full 3 seeds launched in parallel upfront
2. **Every other experiment**: staged 1+2 — launch seed 1, then conditionally launch seeds 2+3 based on a "within ~5pp of anchor or otherwise informative" gate

Two problems with this:

**Problem 1: "within ~5pp of anchor" is incentive-inverted.** The most interesting cases — big improvements or big regressions — are exactly the ones the gate filters out. A +20pp gain ("not close to anchor") would be marked uninteresting and skip seeds 2+3; a flat result ("within 5pp") would launch them. We'd waste seeds on confirming nothing and skip verification of real signals.

**Problem 2: Upfront 3-seed for anchor wastes compute on bugs.** After the R4→R5 codebase churn (V5 env, eval-determinism fix per prereq P1, new config files for streams 3-5 per prereq P5), default configs are more likely than usual to have bugs. Launching 3 seeds in parallel means 3× compute wasted before the bug surfaces. Staging would catch it once.

## Decision

**Stage every experiment**, anchor calibration included. The 1+2 protocol is universal — no exceptions.

**Replace the gate criterion** with "seed-1 not cratered":
- Seed-1 training succeeded (didn't crash, didn't NaN)
- AND seed-1 composite ≥ 10% absolute (above the dumbest baseline)
- AND for d08-d09 paradigm-discovery slots: the hypothesis is not clearly falsified at single-seed level

If all three: orchestrator launches `submit_seeds_2_3.sh`.
If any fails: result stays single-seed; cannot be reported as a sub-2pp claim per program.md §2.

**Eliminate the `anchor-calibrator` subagent.** Its work folds into the normal flow:
- builder → code-reviewer → SLURM → debugger (on failure) → initial-analyzer
- After initial-analyzer's 3-seed aggregation, special-case (stream ∈ phase-1 paradigms AND batch == 1) to additionally write `state/anchors/{stream}.json` — a 5-line script, not a subagent

## Consequences

- ✅ Uniform protocol across all 44 experiments → one mental model, one orchestrator handler
- ✅ Bug detection happens at seed-1 cost everywhere, not seed-3 cost for anchors
- ✅ Gate criterion no longer punishes interesting results
- ✅ Subagent roster simplifies (count change: −1 from anchor-calibrator, balanced by +1 from code-reviewer in ADR 0006)
- ❌ Anchor calibration takes ~12h more wall-clock (one train cycle) due to staging — small relative to ~2-month calendar
- ❌ "Phase 1 batch 1 special" exception language must be scrubbed from program.md §4.4-4.5 and anchor-related subagent text

## Alternatives considered

- **Keep anchor upfront-3, fix gate criterion only**: rejected — preserves wall-clock but loses bug-detection benefit; anchor-calibrator subagent stays as a special case
- **Keep "within 5pp" gate**: rejected — incentive-inverted (see Problem 1)
- **Always launch seeds 2+3 when seed-1 succeeds**: rejected — wastes compute on cratered results

## Deferred sub-questions (Q7)

These were not resolved in this grilling session and were flagged for future:
- **Sharper definition of "otherwise informative"** for seed-1 results that pass the cratered floor but don't show a clear improvement — does this require an advisor-consult call, or is orchestrator discretion sufficient? **Resolved by ADR 0008** (cratered-only gate; no middle-band sub-gate).
- **Phase-2/3 anchor reference assignment**: when a d06 slot combines offline RL with PIL Control, which phase-1 anchor governs its gate? Brainstormer assigns at slot-design time, or orchestrator at gate time? **Still open** — tracked as Q7b in OPEN_QUESTIONS.md.
