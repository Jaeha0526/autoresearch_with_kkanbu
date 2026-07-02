# ADR 0013: Round5b ablation uses a static taste digest, not vanilla-no-graph

## Status

Accepted — 2026-06-03

> **Amended 2026-06-04 by ADR 0014 (profile switch):** the digest source
> profile is `scientist` (canonical snapshot
> `round5_preparation/kkanbu_evaluate/.../interaction_017_after.db`), not
> `jaeha_not_advisor`. R5b lifts taste chunks from that in-repo snapshot —
> the file R5's own kkanbu reads against. The "gated on cluster DB-access"
> dependency in the Decision and Consequences sections below is moot under
> ADR 0014.

## Context

program.md §7 and kkanbu_overview §8 locked R5b as: bypass each kkanbu MCP
call, route the same prompt to a **vanilla Claude with no knowledge graph and
no persistence**. Stated purpose: isolate "the graph-retrieval + grounding
contribution."

But vanilla-no-graph **conflates two effects**:
1. whether <user>'s taste *content* helps at all, and
2. whether kkanbu's *live retrieval machinery* (per-decision subgraph fetch,
   confidence calibration, honest "I haven't thought about this") helps.

A taste-blind baseline makes the headline R5-vs-R5b comparison nearly
uninformative — an oracle with taste beats one without, trivially.

## Decision

**R5b becomes the static-taste arm.** Instead of calling live kkanbu,
**chunks of <user>'s taste are copied from his `jaeha_not_advisor` kkanbu profile
and pasted directly into the R5b copies of the 4 kkanbu-calling subagent prompt
(`.md`) files** (`advisor-consult`, `websearcher`, `brainstormer`,
`mechanism-analyzer`) — each bypassed kkanbu call is replaced by this pasted-in
static taste. The vanilla-no-taste arm is **dropped** (replaced, not added — no
extra compute). Exactly which chunks, how many, and how they are formatted is
**deliberately left loose** — decided at R5b authoring time. The paste-in is a
**one-time setup step performed before R5b's streams begin** (a pre-launch
prerequisite, like R5's §8 gates — not part of the in-loop cycle).

**R5's own subagents stay digest-free** — they rely on live retrieval only.
This intentionally breaks "prompt scaffolding held constant" in a controlled
direction: both arms hold the taste *content* constant, so the comparison
isolates **live, per-decision graph retrieval + grounding + calibration vs a
static digest of the same taste** — exactly what kkanbu_overview §8's delta
table claims is kkanbu's value-add.

**Which chunks to paste** (which taste excerpts, how many, formatting) is
intentionally loose and defers to R5b authoring (post-R5), gated on the
cluster DB-access open question (OPEN_QUESTIONS "Locate <user>'s kkanbu graph
DB" — you must be able to read his profile to lift the chunks). The *design*
is locked now for symmetry, exactly as §7 locks R5b.

## Consequences

- ✅ The headline R5-vs-R5b comparison now tests the expensive live machinery
  against a cheap static alternative — a publishable ablation rather than
  "oracle vs nothing."
- ✅ Controls for taste content; isolates the retrieval/grounding/calibration
  mechanism.
- ✅ No extra compute (one R5b run; replaced, not added).
- ❌ Amends ADR 0010's "R5b's vanilla Claude has no graph" symmetry consequence
  and program.md §7 / kkanbu_overview §8.
- ❌ Requires a manual step at R5b authoring to lift the taste chunks from the
  profile and paste them into the subagent prompts; depends on resolving
  cluster DB access.
- ❌ R5b is no longer "scaffolding held constant" — R5b carries *more* static
  context than R5. This asymmetry is deliberate (it is the measured quantity)
  but must be stated plainly in the paper's Appendix B.

## Alternatives considered

- **Add a third arm** (R5c = static digest; keep vanilla R5b): rejected — each
  arm is a full 44-experiment run; the vanilla arm answers a question nobody
  doubts.
- **Keep vanilla-no-graph R5b:** rejected — conflates taste-content with
  retrieval-mechanism; weak comparison.
- **Give R5's subagents the digest too:** rejected — collapses the contrast
  (R5's point is live retrieval).

## Open

- **Which taste chunks to paste** (selection / amount / formatting).
  Intentionally loose; decided at R5b authoring. Tracked in OPEN_QUESTIONS.
