# ADR 0006: Add code-reviewer subagent between builder and SLURM launch

## Status

Accepted — 2026-05-28

## Context

R4 flow: `starter → builder → orchestrator launches SLURM`. No review step between builder commit and submit. If the builder produced buggy code, SLURM was the arbiter — one bad cycle costs ~12h compute + a debugger invocation + a builder re-invocation.

Cost-benefit math:
- LLM review: ~3-5 min latency, ~$0.10-$1 per slot
- Bad SLURM cycle: ~12h compute, ~$5-20 per slot equivalent
- Over 44 experiments, even modest catch rate (30%) saves dozens of hours

Review is also useful for catching constraint violations the builder didn't explicitly verify: card.parts-1-4 unchanged, fair-comparison immutables respected, hyperparameter choices documented.

## Decision

Add a new `code-reviewer` subagent in the flow:

```
starter → builder → code-reviewer → [PASS → orchestrator launches submit.sh]
                                  → [SUGGEST → log suggestions, launch anyway]
                                  → [FAIL → re-invoke builder with diagnostic]
```

Reviewer reads:
- Card parts 1-4 (the contract)
- Commit diff (`git diff round5a/exp-r5-{stream}-B{N} lite`)
- Scripts written to `<worktree>/scripts/`
- The builder's handoff memo

Reviewer returns one of:
- **PASS** — implementation matches card; no constraint violations
- **SUGGEST** — minor concerns; not blocking. Launch SLURM anyway; suggestions noted for next builder
- **FAIL** — implementation diverges from card, violates a constraint, or has a clear bug. Re-invoke builder with diagnostic

**Caps**:
- 3 review-FAILs on a single slot → slot marked `skipped` with `reopen_candidate: true` (separate counter from SLURM ALGO cap of 5)
- 3 consecutive skipped batches in the same stream (any cause) → stream abandoned (see ADR 0007)

**Model**: Claude (Opus or Sonnet) for R5. Codex (or another model) can be added as a parallel `code-reviewer-codex` subagent later if R5b symmetry permits.

## Consequences

- ✅ Catches builder bugs before they consume ~12h of compute
- ✅ Catches card-implementation drift (most common LLM mistake — paraphrasing the spec)
- ✅ Catches constraint violations (LIDAR-only, MLP sizes, locked card fields)
- ✅ One more touchpoint for autonomous decision-making — fits ADR 0007's autonomous-loop policy
- ❌ Subagent count: 10 → 11 (offsets the −1 from ADR 0004 eliminating anchor-calibrator)
- ❌ Adds ~3-5 min wall-clock per slot
- ❌ Adds an LLM call per slot (~$5-45 aggregate cost across 44 experiments)
- ❌ Review FAIL bookkeeping is a new dimension; separate counter from SLURM ALGO failures
- ❌ Risk: reviewer is overly strict on novel implementations (d08-d09 paradigm-discovery), causing premature slot skips. Mitigation: SUGGEST tier exists for "concerns but not blocking"

## Alternatives considered

- **Builder self-reviews via Skill('superpowers:requesting-code-review')**: rejected — self-review has lower catch rate than independent review
- **Orchestrator ad-hoc Agent() call without dedicated subagent definition**: rejected — loses structured PASS/SUGGEST/FAIL semantics and auditability
- **No review, trust builder + smoke test**: rejected — expected wasted compute exceeds review cost by ~10×
- **Multi-model review (Claude + Codex from the start)**: rejected for R5 — Codex integration is new infrastructure (no MCP, would need OpenAI API). Door left open architecturally
