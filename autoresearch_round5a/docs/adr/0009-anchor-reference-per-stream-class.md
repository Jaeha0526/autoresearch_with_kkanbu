# ADR 0009: Anchor reference policy — per-stream-class, picked by brainstormer at slot-design time

## Status

Accepted — 2026-05-30

> **Amended 2026-06-03 by ADR 0012 (phases removed):** "phase-1 stream" reads
> "paradigm stream" throughout. The `d10`/`d11` row changes — batch-1
> references an assigned baseline paradigm (bar = that paradigm's anchor);
> later batches reference the current champion card_id (bar = its composite).
>
> **Amended 2026-06-21 (provisional anchors not numerically usable):** a
> referenced anchor with `provisional: true` (incomplete density sweep, e.g. a
> human-seeded batch-0 anchor) is **not** a valid numeric threshold. It is
> treated as *unavailable* exactly like an abandoned stream: dropped from
> `max(referenced means)`, and if no non-provisional reference remains the slot
> goes anchorless (the `expected_falsification` clause carries the bar). A
> paradigm stream whose own anchor is provisional judges its batches against the
> falsification clause until a complete 6-density value replaces it. Enforced in
> `program.md §4.5` + the two analyzers + the brainstormer.

## Context

Program.md §4.5 originally hand-waved phase-2/3 anchor assignment:
"the phase-1 anchor of whichever paradigm the stream's experiment most
resembles." Q7b in OPEN_QUESTIONS.md flagged two problems:

1. **Who picks, and when?** For hybrid slots (e.g., a `d06` slot fusing
   offline RL with PIL Control), at least two phase-1 anchors are
   plausible references. If the orchestrator picks at gate time, the
   choice is post-hoc — a selection-bias surface.
2. **What if the anchor doesn't exist?** ADR 0007 added stream
   abandonment after 3 consecutive skips. If `pil_trajectory` abandons
   in phase 1, the `pil_trajectory` anchor JSON is never written, and
   any phase-2/3 slot that would have referenced it is anchorless.

Additionally, the hand-wave conflated stream classes that shouldn't be
treated uniformly:
- **d08–d09 (totally new paradigms)** have no meaningful phase-1 anchor
  by construction — their threshold is the `expected_falsification`
  clause, not a paradigm baseline.
- **d10–d11 (tuning)** tune a specific candidate card; the correct bar
  is "beat that candidate's composite," not "beat the candidate's
  paradigm anchor" (which could be 10+ points lower than the candidate
  itself).

## Decision

**Picker:** brainstormer assigns `anchor_reference` at slot-design time,
recorded in card part 1 (so it's locked before any seed-1 result exists,
auditable by code-reviewer and downstream readers). Orchestrator never
picks anchors post-hoc.

**Per-stream-class field policy:**

| Stream class | `anchor_reference` | Threshold for "interesting" |
|---|---|---|
| Phase-1 (`pure_rl` … `pil_trajectory`) | Implicit — own stream; field omitted or `null` | This stream's anchor JSON at `state/anchors/{stream}.json` (post-batch-1) |
| `d06`, `d07` (hybrid/improvement) | List of 1–2 phase-1 stream names | `max(referenced anchor means)` |
| `d08`, `d09` (totally new paradigms) | `null` | `expected_falsification` clause from card part 4 — no anchor comparison |
| `d10`, `d11` (tuning) | Specific card_id being tuned (e.g., `"pure_rl-B4"`) | That card's composite (mean ± CI) |

**Hybrid (2-list) reduction:** `max(referenced anchor means)`. The
experiment must beat the best of its lineage. Rejects mean/median
reductions because they let hybrids look successful even when neither
parent paradigm would have.

**Abandoned-anchor fallback (resolves ADR 0007 §"Open"):**
1. At the *next* batch's slot-design time for any affected stream, the
   brainstormer reads `state/streams/{stream}.json` for the referenced
   stream(s). If `status: "abandoned"`, brainstormer **re-picks**
   `anchor_reference` with kkanbu's input — usually the other anchor in
   a 2-list survives.
2. If *all* references in a 2-list are abandoned (cascade case), the
   slot goes **anchorless**: `anchor_reference: null` and card part 3
   explicitly notes "anchor stream(s) X, Y abandoned; threshold defined
   by `expected_falsification` clause instead."

## Consequences

- ✅ No post-hoc selection bias on anchor assignment.
- ✅ Tuning streams (d10–d11) have a meaningful bar (beat the tuned
  candidate), not a bar that's trivially clearable from a regression.
- ✅ Discovery streams (d08–d09) operate on falsification rather than a
  pretend-anchor — matches what they're actually for.
- ✅ Abandonment cascade is bounded and graceful (re-pick → anchorless),
  doesn't block the loop.
- ✅ `card.anchor_reference` makes the choice reviewable by code-reviewer
  (ADR 0006) and visible in paper-writing artifacts.
- ❌ Card schema gains a typed field (`null | str | list[str] | card_id`).
  Brainstormer prompt, experiment-starter transcription, and any
  card-rendering tooling need a small update.
- ❌ Phase-2/3 brainstormer must read `state/streams/*.json` for
  abandonment status before fixing `anchor_reference`. New cross-stream
  read; small cost.

## Alternatives considered

- **Orchestrator picks at gate time:** rejected — post-hoc selection
  bias surface.
- **Best-of-all-anchors as single global reference:** rejected —
  contradicts program.md §4.5's "no single leader" stance; demoralizes
  hybrids whose lineage isn't the leader.
- **Always-required `anchor_reference` field for every stream:**
  rejected — discovery slots (d08–d09) have no meaningful anchor by
  construction; forcing the field would invite anti-pattern numbers
  (e.g., referencing the "closest" paradigm to a totally-new method).
- **Mean-of-references for 2-lists:** rejected — easier to beat than
  max; lets hybrids look successful when neither parent would have.
- **d10–d11 references stream name (paradigm anchor):** rejected — a
  tuning slot lands at 70% while tuning a 75% candidate would be called
  "interesting" if it beat the 65% paradigm anchor, despite being a
  regression vs the thing it tuned.
- **Median-of-surviving-phase-1-anchors as abandonment fallback:**
  rejected — re-introduces single-leader bias through the back door.
- **Always anchorless on abandonment (no re-pick):** rejected — throws
  away the comparison even when an obvious alternative survives.

## Open

None for the anchor-reference policy.
