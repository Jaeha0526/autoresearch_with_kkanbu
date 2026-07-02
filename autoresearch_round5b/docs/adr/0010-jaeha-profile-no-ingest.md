# ADR 0010: R5 uses <user>'s kkanbu profile, with strict no-ingest discipline

## Status

Accepted — 2026-05-30

> **Amended 2026-06-03 by ADR 0013 (R5b redesign):** the "R5b's vanilla Claude
> has no graph" symmetry consequence is superseded — R5b now injects a static
> taste digest extracted from `jaeha_not_advisor`. The no-ingest discipline
> for R5 itself is unchanged.
>
> **Superseded 2026-06-04 by ADR 0014 (profile switch):** the "R5 uses
> `jaeha_not_advisor` unconditionally" decision is reversed — R5 now uses the
> `scientist` profile from a repo-frozen snapshot
> (`round5_preparation/kkanbu_evaluate/.../interaction_017_after.db`), and
> R5b's digest is lifted from the same file. ADR 0010's no-ingest discipline,
> contamination criteria (`source=autoresearch` / `debug_learning` from
> autoresearch), and halt-not-degrade stance carry forward unchanged and apply
> to `scientist` identically. The "fresh `eloise_r5` profile" branch (already
> dropped here) is also moot under ADR 0014.

## Context

R5's kkanbu oracle uses an existing profile, `jaeha_not_advisor`, built
from interview sessions with a different researcher (<user>) who handed
off the research direction to the current R5 owner (Eloise). Program.md
§8 P3 originally allowed three branches when inspecting the graph on
cluster:

1. Healthy → keep `jaeha_not_advisor`, optionally ingest R5-specific docs
2. Prunable contamination → prune + keep
3. Unsalvageable OR decide-to-switch-to-Eloise → build fresh `eloise_r5`
   profile (1–2 weeks of `kkanbu_ingest` + `kkanbu_curious` sessions)

Two questions were left open (OPEN_QUESTIONS.md "Profile-owner decision"
and "Taste-insertion protocol"):

- **Whose taste should R5 reflect — <user>'s or Eloise's?** The branch-3
  "switch to Eloise's taste" is a *taste* pivot dressed as a fallback;
  it has different consequences from the technical-only "graph is broken"
  fallback.
- **Should R5-specific docs be ingested into <user>'s graph?** The "optionally
  `kkanbu_ingest`" line in branch 1 is an active contamination decision
  that has paper-Appendix-B credibility implications.

## Decision

**Profile owner:** R5 uses `jaeha_not_advisor`. The "fresh `eloise_r5`
profile" branch is dropped from the protocol. The decision is not
contingent on graph health; it reflects R5's intent to use <user>'s
calibrated taste regardless of whether Eloise would have picked
differently.

**Ingest discipline:** No R5-specific docs are ingested into <user>'s
graph. No program.md, no paper §1-3, no §4 results, no resource docs.
The graph remains as-is from R4-era. Project context reaches kkanbu only
through per-call prompt scaffolding (brainstormer quotes program.md §12
anchors verbatim, websearcher includes anchor mean ± CI in its report,
etc.).

**Contamination criteria for pruning:** When cluster inspection finds
contamination, the prune target is:
- Any node with `source=autoresearch` (any session originating from the
  autoresearch loop)
- Any `debug_learning` node from an autoresearch session

Run as a SQL pattern against `~/.kkanbu/jaeha_not_advisor/knowledge.db`;
mechanical, no per-node judgment.

**Unsalvageable fallback:** Not pre-designed. The premise of "<user>'s
graph is irretrievably broken" is judged unlikely enough that designing
an automated fallback is not worth it; if it happens, halt R5 and
recover ad-hoc (contact <user>, restore from `.auto_sync_logs/`, etc.).
R5 does *not* degrade to vanilla Claude — that would collapse R5 into
R5b and invalidate the comparison the round was built to support.

## Consequences

- ✅ Eliminates a multi-week branch (the fresh-`eloise_r5` build) from
  the prereq protocol.
- ✅ Preserves Appendix B's "uncontaminated taste oracle" claim.
- ✅ Preserves R5/R5b symmetry: R5b's vanilla Claude has no graph;
  R5's kkanbu has only <user>'s pre-R5 graph (no R5-doc bias).
- ✅ Cluster session is mechanical: inspect → prune via SQL pattern →
  proceed. No judgment calls per node.
- ❌ Jaeha's taste advice may feel generic for R5-specific decisions
  because the graph holds no project-specific knowledge. Mitigation:
  per-call prompt scaffolding (already in place across brainstormer,
  websearcher, mechanism-analyzer) includes the relevant project anchors
  verbatim — kkanbu's reasoning runs against context provided at call
  time, not graph-resident project knowledge.
- ❌ If the graph is broken on cluster, no automated recovery path
  exists. Accepted risk per "halt + ad-hoc rescue" stance.

## Alternatives considered

- **Fresh `eloise_r5` profile:** rejected — 1–2 week cost, breaks
  Appendix B's calibration claim, and the user's research stance is to
  use <user>'s taste as the R5 oracle.
- **Ingest paper §1-3 methods only into <user>'s graph:** rejected —
  partial ingestion still weakens Appendix B; brainstormer's per-call
  scaffolding already provides this context without graph modification.
- **Inspect-then-decide contamination criteria:** rejected — leaves the
  cluster session judgment-heavy and unauditable later. Strict
  pre-committed pattern is mechanical and reviewable.
- **Degrade to vanilla Claude on unsalvageable graph:** rejected —
  collapses R5 into R5b; not a degradation but a category change.

## Open

None.
