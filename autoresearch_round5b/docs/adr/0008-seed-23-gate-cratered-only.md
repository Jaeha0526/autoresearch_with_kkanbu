# ADR 0008: Seed-2+3 launch gate is cratered-only — no middle-band sub-gate

## Status

Accepted — 2026-05-30

> **Amended 2026-06-03 by ADR 0012 (phases removed):** "phase-2 brainstormer" /
> "phase-2 brainstorming" read "the next-batch brainstormer" / "next-batch
> brainstorming" (brainstorming is now per stream/batch — there is no phase
> actor); "phase-2/3 anchor reference assignment" reads "later-batch anchor
> reference assignment." The cratered-only seed-2+3 gate decision itself is
> unchanged.

## Context

ADR 0004 set the staged 1+2 protocol's gate as "seed-1 not cratered":
training succeeded AND composite ≥ `cratered_threshold_pct` (10%) AND for
d08-d09 paradigm-discovery slots the hypothesis is not clearly falsified
at single-seed level. ADR 0004 left a sub-question open (recorded as Q7a
in OPEN_QUESTIONS.md): what about seed-1 results that pass the cratered
floor but land far below the anchor — e.g., 12% composite when the anchor
is 75%? Should orchestrator launch seeds 2+3 unconditionally, or apply a
sub-gate ("clearly improving OR clearly regressing") that skips noise?

Four candidate policies were on the table:

- **(a) Always launch** if not cratered — one rule, accepts wasted seed-pairs on flat outcomes.
- **(b) Width filter** — skip seeds 2+3 if `|seed1 − anchor| < 2 · anchor_CI` AND `seed1 > floor`.
- **(c) Per-decision kkanbu consult** on ambiguous cases — bounded discretion.
- **(d) Per-stream-type policy** — d08-d09 always launch, d10-d11 only on improvement.

## Decision

**(a) Always launch.** The seed-2+3 gate is **cratered-only**, exactly as
program.md §4.4 already reads. No middle-band sub-gate, no per-case
kkanbu consult, no per-stream policy carve-outs.

## Consequences

- ✅ One rule across all 44 experiments. Same mental model as ADR 0004.
- ✅ Flat results get verified as flat (with CI) — phase-2 brainstormer
  can act on real evidence rather than single-seed noise.
- ✅ No new latency surface (no kkanbu hop per borderline seed-1).
- ✅ Compatible with ADR 0007's autonomous-loop spirit (no per-slot
  judgment calls inserted into the hot path).
- ❌ Some wasted seed-pairs on truly flat experiments. Bounded: 44
  experiments cap the worst case; the cratered floor (10%) already
  removes the obvious waste.

## Alternatives considered

- **(b) Width filter**: rejected — re-introduces the "within 5pp of anchor"
  incentive inversion that ADR 0004 specifically removed, dressed in a
  CI-aware costume. A flat single-seed result is the *least* informative
  outcome; killing it gives you no evidence either way. Phase-2 brainstorming
  on this stream needs the 2+3 seeds to know whether "flat" is real.
- **(c) Per-decision kkanbu consult**: rejected — violates the autonomous-loop
  spirit of ADR 0007 (per-slot human/oracle intervention is exactly what
  ADR 0007 restricted). If the kkanbu signal is genuinely useful here, the
  right place to surface it is as a *hint* to the next batch's brainstormer
  (e.g., "your stream's last seed-1 was bottom-decile"), not as a launch
  gate.
- **(d) Per-stream-type policy**: rejected — the legitimate part of this
  proposal (paradigm-discovery slots launching even on weak signal to
  pin down the hypothesis) is *already covered* by the "hypothesis not
  clearly falsified" sub-clause of the cratered gate for d08-d09. The
  remaining content (d10-d11 tuning streams skipping seeds 2+3 on
  non-improvement) is the same incentive inversion as (b), scoped to
  fewer streams.

## Open

None for this gate. Q7b (phase-2/3 anchor reference assignment, including
the abandoned-anchor fallback) remains open and is tracked separately.
