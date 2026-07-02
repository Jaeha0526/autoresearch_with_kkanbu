# ADR 0007: Fully autonomous loop; stream abandonment after 3 consecutive skips

## Status

Accepted — 2026-05-28

> **Amended 2026-06-03 by ADR 0012 (phases removed):** the autonomous-loop
> and stream-abandonment rules stand; the "phase synchronization proceeds
> without abandoned streams" clause is moot (no synchronization) and removed.

## Context

R4 subagents wrote `state/blocked.md` whenever something went wrong, with implicit expectation that the human (orchestrator-as-human) would periodically check the file and intervene per-slot. This created an ambiguous operating model: was the loop autonomous, or supervised? Different subagent prompts read differently on this.

The grilling clarified: **the loop is meant to be fully autonomous**. Human attention should be reserved for prerequisites (P1-P6), halting the whole loop entirely, or restart-after-eval-bug-discovery. Per-slot intervention is incompatible with the 2-month calendar and the user's stated preference to be hands-off.

But fully-autonomous needs a stopping rule for pathological cases — a slot that keeps failing review, or a stream that keeps producing unimplementable proposals. Without one, the loop spins indefinitely.

## Decision

**Loop is fully autonomous.** Concretely:

1. `state/blocked.md` is a **log of auto-skipped slots and their reasons**, NOT a queue of pending human decisions. Every subagent's "write blocked.md and wait" pattern is reworded to "write blocked.md and auto-skip with reason."

2. **Per-slot termination rules** (any of the following → slot `skipped`, `reopen_candidate: true`):
   - SLURM ALGO cap: 5 ALGO-class debugger attempts (existing program.md §4.6)
   - Code-reviewer FAIL cap: 3 review-FAILs (new, ADR 0006)
   - Brainstormer dry: kkanbu explicitly proposes `skipped` for the slot

3. **Stream abandonment rule** (new): if 3 **consecutive** batches in the same stream are skipped (for any cause), the stream is **abandoned**. No future batches run for that stream. Phase synchronization proceeds without abandoned streams — they don't block siblings.

4. **Human intervention is restricted to**:
   - Prerequisites P1-P6 (one-off setup before phase 1)
   - Halting the entire loop (kill the orchestrator process)
   - Eval-bug discovery (see ADR for §9 resolution) — decides whether to restart autoresearch with corrected eval
   - Periodic check-ins to read `state/maintainer_report.md` for situational awareness (not action)

## Consequences

- ✅ Loop runs hands-off through 2-month calendar
- ✅ Bounded compute exposure to any individual stream's pathologies
- ✅ Clear single mental model: "the loop is autonomous; you check it like a long-running build"
- ✅ Stream abandonment is a real pattern signal — if 3 batches in a row fail, the paradigm probably has a fundamental incompatibility with our setup
- ❌ Risk: abandoning a stream means losing a paradigm comparison. Phase 1 anchor coverage shrinks if a phase-1 stream abandons early.
- ❌ Risk: a single bad day of kkanbu proposals could cascade 3 consecutive skips in a stream that's otherwise fine
- ❌ `state/blocked.md` semantics change — historical R4 subagent text needs rewording

## Alternatives considered

- **Per-slot human intervention model (R4 status quo)**: rejected — incompatible with hands-off 2-month operation; user preference is autonomous
- **Slot skip only, never stream abandonment**: rejected — a stream can be fully skipped through all 4 batches; phase sync still waits for it; compute wasted on retrying a fundamentally stuck paradigm
- **Stream abandonment on first 3-FAIL slot**: rejected — single bad slot (kkanbu brain fart) shouldn't kill a paradigm
- **Weaker pattern: 2 consecutive skips → abandon**: rejected — less protective against transient bad-takes; loses more data

## Resolved follow-ups

**Abandoned-anchor cascade:** ADR 0009 specifies that the next batch's
brainstormer re-picks `anchor_reference` from surviving streams. If all
references in a 2-list are abandoned, the slot goes anchorless and uses
the `expected_falsification` clause as its bar.
