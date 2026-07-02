# ADR 0014: R5 uses the `scientist` kkanbu profile from a repo-frozen snapshot

## Status

Accepted — 2026-06-04

**Supersedes ADR 0010** ("R5 uses `jaeha_not_advisor`, with strict no-ingest
discipline") on the question of *which profile R5 uses*. ADR 0010's no-ingest
discipline and contamination criteria carry forward unchanged and apply to the
`scientist` profile.

## Context

ADR 0010 locked R5 onto the `jaeha_not_advisor` kkanbu profile. Two facts have
since changed the calculus:

1. **`jaeha_not_advisor` is inaccessible from this account.** Per
   `OPEN_QUESTIONS §1` (verified 2026-05-30), the DB lives at
   `<home>/.kkanbu/jaeha_not_advisor/knowledge.db`, which is
   permission-denied to `<user>`. The "how does the kkanbu MCP access <user>'s
   profile DB?" question has been open since 2026-05-30 with no resolution.
2. **A populated, R5-research-relevant profile already exists in the repo.**
   `round5_preparation/kkanbu_evaluate/new_profile/try1/interactions/`
   contains 17 timestamped curious-interview interactions plus DB snapshots
   recording <user>'s research disposition (relayed by claude in English from
   <user>'s answers). The final snapshot — `interaction_017_after.db` — holds
   47 nodes and 62 edges spanning value (16), pattern (12), observation (10),
   reasoning (8), and preference (1), with high-confidence content on the
   R5-specific stance (single-density-as-control, mechanistic-understanding
   over score, training-method as the lever, "informatively wrong" as the
   normal motion of research, Occam-overreach self-caution).

A sanity-check `kkanbu_answer` (`learn=False`) against this profile on
2026-06-04 returned `confidence=0.863`, `llm_confidence=0.95`, no flag, and
an answer that quoted the matching high-confidence nodes and even retrieved
the self-flagged Occam-overreach caveat from `interaction_008` as a caution.
The live retrieval + grounding + calibration loop demonstrably works against
this graph for the kind of question R5 subagents will ask.

## Decision

**R5 uses the `scientist` kkanbu profile.** The canonical source is
`round5_preparation/kkanbu_evaluate/new_profile/try1/interactions/interaction_017_after.db`
— frozen by filename for the duration of R5. Any later interview turns
collected into newer snapshots are out of scope for this round; a re-point
to a newer canonical requires a new ADR.

**R5b's static taste digest source is the same snapshot.** ADR 0013's
"chunks copied from jaeha_not_advisor" clause is amended to read "chunks
copied from `scientist` (canonical snapshot per ADR 0014)." Both arms now
hold the *taste content* constant against the same in-repo artifact;
ADR 0013's isolated quantity — live retrieval/grounding/calibration vs a
static digest of the same taste — is preserved exactly.

**G2 prerequisite is rewritten.** The old G2 ("inspect + SQL-prune <user>'s
graph on cluster") is replaced by an install-and-verify procedure: copy the
canonical snapshot to `~/.kkanbu/profiles/scientist/knowledge.db`, login,
verify row counts via `kkanbu_status`, and run an LLM-tool ping
(`kkanbu_answer` with `learn=False`) to prove the MCP server's
`ANTHROPIC_API_KEY` is reaching the answer-LLM call. Full procedure in
`resource/logistics/prerequisites.md` G2 section.

**No-ingest discipline carries forward.** ADR 0010's contamination criteria
(`source=autoresearch` or `debug_learning` from autoresearch sessions) and
the "no R5 docs ingested into the graph" rule apply to `scientist`
identically. If any contamination is observed in a future snapshot, the
same SQL-prune pattern applies before installation.

## Consequences

- ✅ Closes `OPEN_QUESTIONS §1` ("Locate <user>'s kkanbu graph DB"): moot
  because R5 no longer reads <user>'s home-dir profile.
- ✅ R5 is now repo-reproducible: anyone with the repo can install the
  exact profile R5 ran against, with no cluster-specific access path.
- ✅ R5b symmetry is *strengthened*: the digest is lifted from the same
  in-repo file, not a profile that may have evolved between R5 and R5b
  authoring. ADR 0013's measured quantity (live retrieval vs static
  digest of same taste) becomes machine-and-time invariant.
- ✅ G2 procedure becomes mechanical (file copy + login + ping) instead
  of cluster-specific (SQL prune against a remote DB). Halt-branch
  surface shrinks to install-fails or LLM-ping-fails — both diagnosable
  in seconds.
- ✅ Surfaces the `ANTHROPIC_API_KEY` MCP-server-env requirement
  explicitly in G2 (caught during sanity-check; old G2's read-only
  procedure would have missed it and let streams fail at first
  brainstormer kkanbu_answer call).
- ❌ The `scientist` snapshot is narrower than `jaeha_not_advisor`
  presumably is — 47 nodes biased toward R5 research disposition rather
  than broad identity. For questions far outside the R5 frame
  (brainstormer drift, off-topic advisor-consults), `scientist` may
  honestly return "I haven't thought much about this yet" more often
  than `jaeha_not_advisor` would have. This is the intended tradeoff:
  cleaner R5 signal, less off-topic coverage.
- ❌ Taste is one extra step from source: <user>'s answers were
  relayed-in-English by claude (per the actor field in the interaction
  JSONs) before distillation, rather than <user> typing into kkanbu
  directly. Sanity-check fidelity (the answer's voice and the retrieved
  Occam-overreach self-caution) suggests this didn't degrade the signal,
  but it is a fidelity step that didn't exist with `jaeha_not_advisor`.
- ❌ Snapshot is frozen by ADR. New curious-interview interactions
  collected after 2026-06-04 don't enter R5's profile without a new ADR
  re-pointing the canonical. Accepted: R5's comparison value depends on
  arm-to-arm consistency, not on absorbing every new insight.

## Alternatives considered

- **Keep `jaeha_not_advisor` and resolve cluster DB access first:**
  rejected — the question has been open since 2026-05-30 with no
  diagnosed resolution path; all three hypothesized access mechanisms
  (run-MCP-as-<user> / copy-to-<user>-readable / group-read permissions)
  require either <user>'s intervention or root, neither on a clear ETA.
  Frozen-in-repo eliminates the entire branch.
- **Build a fresh `eloise_r5` profile from scratch:** rejected — ADR 0010
  estimated 1–2 weeks for `kkanbu_ingest` + `kkanbu_curious` sessions.
  `scientist` already exists and already covers the R5 stance.
- **Track the latest snapshot in `round5_preparation/kkanbu_evaluate/` (re-installable G2):**
  rejected (user decision 2026-06-04). Freezing by filename keeps R5 and
  R5b's digest reading from byte-identical content; if a newer snapshot
  becomes desirable, a new ADR is the right surface for that decision.
- **Add a `canonical.db` symlink/marker in `round5_preparation/kkanbu_evaluate/`:** rejected
  (user decision 2026-06-04) — adds an indirection layer for the same
  end state; the explicit filename in this ADR is the canonical pointer.

## Open

None. Snapshot-evolution policy: any change to which snapshot is canonical
requires a new ADR. Procedural reinstall (e.g., after a corrupted local DB)
copies the same `interaction_017_after.db` and is not a re-pointing.
