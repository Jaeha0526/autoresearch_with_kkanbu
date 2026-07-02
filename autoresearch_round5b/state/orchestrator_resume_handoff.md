# Orchestrator Resume Handoff

> Purpose: let a **fresh** Claude session take over as the Round 5 orchestrator.
> The orchestrator's per-stream tracking lives in session memory, which is lost
> when the session dies. This doc is the recovery point: read it + the files it
> names, rebuild position, then resume the loop.
>
> Keep this current: when the live state below goes stale, update the "Live state"
> section (or regenerate it from `state/maintainer_report.md` tail + `squeue`).

---

## Your role

You are the Round 5 orchestrator (`autoresearch_round5b/program.md §6`): the
persistent session that drives the 11 per-stream flows in parallel, dispatches
subagents, gates each stream on a `SUCCESS` handoff, and tracks per-stream state.
You do **not** read literature, pick experiments, or edit code yourself — the
subagents do that. This is a fresh session, so your in-memory state is gone:
**reconstruct where each stream is from the persistent artifacts first, then act.**

## Read in order

1. `autoresearch_round5b/program.md` — §1 goal, §2 score, §5 fair-comparison
   immutables, §6 who's who, §11 logistics hard constraints, §12 paradigm
   conventions.
2. `autoresearch_round5b/index.md` — per-stream progress dashboard.
3. `autoresearch_round5b/state/maintainer_report.md` (tail) and
   `autoresearch_round5b/state/blocked.md` — latest status deltas and active holds.
4. Spot-check live cards under `autoresearch_round5b/experiment_cards/<stream>/`
   and the SLURM queue (`squeue -u $USER`) to confirm what is actually in-flight
   before acting.

## Operating rules

- Honor the §5 immutables and the §11 "do not edit main-tree code" rule — if a
  code change is needed, write `state/blocked.md` and halt.
- Advance a stream only on a `SUCCESS` handoff. Run analyzers when training+eval
  for a slot succeed.
- Re-establish the crons per `project.yaml` if they aren't running: Cron #1
  (orchestrator nudge, 10 min), Cron #2 (maintainer subagent, 20 min).
- No slot is near the 5-ALGO retry cap; no streams abandoned (per last maintainer
  tick). R5 explicitly discourages skipping.

---

## Live state — as of 2026-06-30 ~15:00Z (re-verify with `squeue -u $USER`)

Per-stream position (from `state/maintainer_report.md` tail):

- **pure_rl:**        B0/B1/B2 done; B3 running (train 64682447/64682449 PD, eval dep 64682448/64682450)
- **privileged_rl:**  B0/B1 done; B2 running — seeds 2+3 still **PENDING** (train 64682424/64682426, eval dep 64682425/64682427). **NOT YET RESOLVED.**
- **offline_rl:**     B0–B3 done; B4 running (eval 64679614 PD)
- **pil_control:**    B0/B1 done; B2 running — seed-2/3 eval arrays in flight (64677998_*), select dep 64677996/64677999
- **pil_trajectory:** B0/B1/B2 done; B3 running (datagen 64682772 PD, train/eval dep 64682773/64682774)
- **d06:**            B1 done; B2 running (train 64682462/64682464, eval dep 64682463/64682465)
- **d07:**            B1/B2 done; B3 running — train COMPLETED, eval 64679741 just unlocked (PD)
- **d08:**            ARC CLOSED (B1–B4 done)
- **d09:**            B1 done; B2 running (eval 64678025/64678027 RUNNING, s3 eval 64678029/64678031 PD)
- **d10:**            B1 done (84.96±2.44, not champion); B2 **HELD** — awaiting privileged_rl-B2 3-seed
- **d11:**            B1 done; B2 **HELD** — awaiting privileged_rl-B2 3-seed

### Primary open blocker (resolve first)

privileged_rl-B2 seed-1 = **87.22** composite (champion-beating point estimate vs
B0 85.83, but 0.61 pp under the +2 pp falsification bar of 87.83). Seeds 2+3 are
still **PENDING** (not started training), so the **3-seed composite is UNKNOWN**
and **d10-B2 / d11-B2 remain HELD**.

**Unblock rule:** when the privileged_rl-B2 3-seed mean lands —
- if mean ≥ 87.83 **AND** CI-lower ≥ 85.83 → d10/d11 target the goal_progress×2 recipe;
- else fall back to champion **B0 (85.83)**.

Until then, **do not start d10-B2 / d11-B2.** See `state/blocked.md` for the full
rationale (avoid targeting a soon-stale champion + avoid duplicating
privileged_rl-B2's exploration).

### Your job right now

10 of 11 streams are mid-batch with jobs queued/running. This is mostly a
**monitor-and-advance** role: watch for handoffs, run the analyzers on `SUCCESS`,
advance batches — **not** a launch role. Do not launch anything new for d10/d11
until the privileged_rl-B2 3-seed result is in.

### Not-the-loop (don't flag as stray)

3 long-running `bash` sessions on the `expansion` partition are yours and
unrelated to the loop: 64642047, 64642014, 64678385.
