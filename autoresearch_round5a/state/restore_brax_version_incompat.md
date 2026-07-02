# Restore-continuation fails: brax RunningStatisticsState `std_eps` mismatch (ALGO)

> Detected 2026-06-24 ~20:00 when all 5 optuna+restore seed-1 trains FAILED at startup:
> pure_rl (64544148), d10 c=0.10/0.15/0.30 (64544122/24/26), d11 (64544131).

## Error (identical across all 5)
`TypeError: RunningStatisticsState.__init__() got an unexpected keyword argument 'std_eps'`
…raised while restoring `restore_checkpoint_path = .../014959/.../000402739200`.

## Root cause
The 014959 checkpoint (B0's restore source, trained earlier) serialized its observation
normalizer as a `RunningStatisticsState` that INCLUDED a `std_eps` field. The brax version in
the current venv has a `RunningStatisticsState` WITHOUT `std_eps`, so reconstructing the
normalizer from the old checkpoint dict passes an unexpected kwarg → TypeError. Pure brax
version drift on the restore path. NOT a path-resolution issue (the path resolves fine — the
failure is during deserialization of the restored state).

## Scope
- AFFECTED (restore-continuation from 014959): pure_rl-B1, d10-B1 (3 clip arms), d11-B1.
- UNAFFECTED: privileged_rl-B1 (restore disabled — from-scratch, 75→69D), all BC/offline/
  PPO-from-scratch streams (offline_rl, d06, d07, d08, d09, pil_*).

## Classification: ALGO (restore/checkpoint compatibility, attributable to the experiment).

## Fix direction (for the debugger; shared across the 3 streams)
Make the restore tolerate the old normalizer schema — e.g. strip/ignore the `std_eps` key when
reconstructing `RunningStatisticsState` from the checkpoint (an orbax restore transform / a
compat shim around normalizer deserialization), so the restored mean/std load and `std_eps`
is dropped or defaulted. Do NOT change the science (still optuna params + restore-continuation,
single mutated axis). If a clean restore-compat shim proves infeasible within the retry budget,
escalate: the fallback (train from-scratch) breaks attributability to the 87.5 anchor, so that
is a design-level decision, not a silent builder choice.

## Plan
pure_rl debugger establishes the fix first; d10-B1 + d11-B1 are HELD (logged) pending that fix,
then apply the SAME shim per-worktree. Each stream has its own ALGO attempt counter (this = #1).

## FOLLOW-ON (ALGO #2): restored `count` is a dict `{hi,lo}` → `dict + tracer` crash
After the std_eps shim, the restore + first eval SUCCEED (pure_rl reached "Step 0 | Reward 237"),
but the first PPO `running_statistics.update()` crashes with
`TypeError: unsupported operand type(s) for +: 'dict' and 'DynamicJaxprTracer'`. Cause: the 014959
anchor's normalizer `count` was an old-brax UInt64 → orbax restores it as a dict `{'hi':0,'lo':402739200}`;
current brax's `count` is a scalar. `normalize()` never reads count (attempt-1 smoke test missed it);
`update()` adds to it. **Fix (pure_rl commit f826602fcb, in restore_compat.py's tolerant proxy, additive/idempotent):**
collapse `{hi,lo}` → scalar `((hi<<32)|lo).astype(float32)`. Applies VERBATIM to pure_rl/d10/d11
(all restore 014959). pure_rl relaunched 64548121/22; d10/d11 getting the same fix (ALGO #2 each).
