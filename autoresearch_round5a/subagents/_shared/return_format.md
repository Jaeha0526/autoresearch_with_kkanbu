# Subagent return format to orchestrator

Every subagent returns a markdown block following this shape:

```markdown
## {subagent-name} complete — {stream}-B{N}[ turn {k}]

**Status**: SUCCESS | PARTIAL | FAILURE
**Action**: <one-word summary, e.g., built | drafted | gave_up | no-op | reviewed_pass | reviewed_fail>

**<Subagent-specific summary lines>**

**Checklist passes**: <n>/<m>
**Blockers** (only if PARTIAL or FAILURE): <description>
```

## Status semantics

Orchestrator advances only on `SUCCESS`.

| Status | Meaning | Orchestrator behavior |
|---|---|---|
| `SUCCESS` | Required work is done. Advance to next pipeline step. | Continue per the flow |
| `PARTIAL` | Some required work missing but recoverable. | May retry once with same parameters |
| `FAILURE` | Invocation failed (infra error, contract violation, missing precondition). | Per ADR 0007: read `state/blocked.md`, auto-skip the slot if the relevant cap (5 SLURM-ALGO, 3 review-FAILs, 3 consecutive stream skips) is reached |

## Important: SUCCESS is about YOUR invocation, not about the work's outcome

- A debugger that **gives up** after 5 ALGO attempts returns `SUCCESS` with `action: gave_up`. The retry rule fired correctly; that's a successful invocation.
- A code-reviewer that returns `FAIL` verdict returns `SUCCESS` with `action: reviewed_fail`. The verdict is in the card; status reflects whether YOUR work succeeded, not whether the build passed.
- A brainstormer whose kkanbu proposed `skipped` returns `SUCCESS` with `action: skipped`. The skip is a valid outcome.
- Only return `FAILURE` if YOU could not perform your contracted work (couldn't read the card, kkanbu was unreachable, worktree git is broken, etc.).

## Action vocabulary (suggested)

| Subagent | Common actions |
|---|---|
| `experiment-starter` | drafted, skipped |
| `experiment-builder` | built, no-op (slot was already skipped) |
| `code-reviewer` | reviewed_pass, reviewed_suggest, reviewed_fail |
| `experiment-debugger` | fixed_and_relaunched, gave_up, infrastructure_retry |
| `experiment-initial-analyzer` | analyzed_single_seed, analyzed_three_seed |
| `experiment-mechanism-analyzer` | turn_{1,2,3}_complete, register_complete |
| `brainstormer` | slot_filled, slot_skipped |
| `websearcher` | search_complete, search_failed |
| `advisor-consult` | consulted |
| `maintainer` | report_updated, stream_abandoned |
