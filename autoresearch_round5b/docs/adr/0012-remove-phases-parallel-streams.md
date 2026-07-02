# ADR 0012: Remove phases — 11 streams run as independent per-stream parallel pipelines

## Status

Accepted — 2026-06-03

## Context

program.md §4.1–4.3 organized R5 as 11 streams advancing through 4 batches
within **3 strictly-sequential phases**, with batches **synchronized within a
phase** (batch N+1 for any stream waits for every in-phase sibling's batch N).
§4.3 itself admitted this is "wasteful in wall-clock."

The phase barrier conflated two distinct things:

- **(A) a scheduling barrier** — phases sequential; batches synchronized.
- **(B) a semantic data dependency** — `d06`/`d07` reference completed phase-1
  anchors; `d10`/`d11` tune candidates from the union of phase-1 + phase-2
  results.

(B) *appeared* to force (A): tuning can't polish a champion before phases 1–2
produce one. But the paradigm baselines `d10`/`d11` would tune **already exist
as runnable configs in `src/navigation`** (`pure_rl/training_config.py`,
`pil_forest_config.py`, the IQL CLI defaults, etc.). A tuning stream can grind
a baseline from t=0 without waiting for any experiment to finish — which
dissolves the apparent dependency.

## Decision

**Phases are removed.** All 11 streams run in parallel from t=0; each stream
advances its **own** batches sequentially (batch N+1 of a stream starts when
*that stream's* batch N reaches terminal status — no cross-stream barrier).
Concurrency is therefore ≤11 experiments in flight (one batch per stream).

**Stream roles persist** (paradigm 1–5 / hybrid 6–7 / new 8–9 / tuning 10–11);
only the phase grouping and sequencing are dropped.

**Anchors become a scoring input, not a scheduling gate.** Each paradigm
stream writes `state/anchors/{stream}.json` after its *own* batch-1; derived
streams consume anchors and sibling cards opportunistically (whatever is
`complete` at brainstorm/scoring time). No stream waits on another.

- **`d10`/`d11` (tuning):** batch-1 tunes a **fixed baseline paradigm assigned
  upfront** by the brainstormer (no results needed → genuinely parallel).
  Later batches **re-target the current champion** = highest-composite
  `complete` card across all streams. Tuning still touches only
  hyperparameters (§5 "tuning by negation"), so any champion — including a
  `d08`/`d09` exotic — is a legal target (grind its hyperparameters, not its
  architecture).
- **`d06`/`d07` (hybrid):** batch-1 designs the hybrid from paradigm *priors*
  (blind to siblings); batches 2–4 fold in emerging paradigm results/mechanisms.
- **`d08`/`d09` (new):** anchorless; start immediately, unaffected.

**Housekeeping:**
- The `phase-coordinator` subagent is **retired** (nothing to coordinate).
  Per-stream batch advancement is the orchestrator's existing job; completion
  is tracked by the maintainer.
- §4.5 anchor special-case key changes from "(phase-1 paradigm AND batch==1)"
  to "(stream ∈ the 5 paradigm streams AND batch==1)".
- Stream abandonment (ADR 0007) still applies per-stream; its "release the
  phase's synchronization wait" clause is moot and removed.

## Consequences

- ✅ Wall-clock: streams no longer idle waiting for siblings; the §4.3 waste is gone.
- ✅ Simpler operating model — no phase machine, no `phase-coordinator`,
  ≤11 concurrent experiments, one mental model ("each stream is its own pipeline").
- ✅ `d10`/`d11` produce useful work from t=0 (baseline tuning) and still polish
  the champion in later batches.
- ❌ **Lost cross-stream context:** a brainstormer no longer sees *all* sibling
  batch-N cards (only those `complete` at the time); batch-1 hybrids are
  designed blind to siblings. Mitigation: later batches consume whatever has
  completed.
- ❌ "Tune the discovered winner" is weaker for batch-1 of `d10`/`d11` (it tunes
  a vanilla baseline); recovered in later batches via champion re-targeting.
- ❌ Amends ADRs 0004, 0007, 0008, 0009 (phase-referencing clauses) and program.md
  §1–§12; amendment notes added to each ADR.

## Alternatives considered

- **Late-binding input gate** (6–7/10–11 idle until referenced inputs exist, no
  global barrier): rejected — `d10`/`d11`'s baselines exist at t=0, so a gate
  buys nothing for them; full parallel is simpler and the user's stated
  preference.
- **Drop the semantic dependency entirely** (6–11 reference whatever exists,
  possibly nothing): rejected — guts what `d10`/`d11` are for.
- **Keep phases, remove only batch synchronization:** rejected — still
  serializes phases 2/3 behind phase 1 for no benefit once baselines are the
  tuning target.

## Open

None.
