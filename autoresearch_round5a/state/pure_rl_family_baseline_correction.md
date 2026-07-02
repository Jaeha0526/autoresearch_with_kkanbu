# CRITICAL: pure_rl / privileged_rl B0 anchor provenance correction

> Raised by cr_pure_rl (FAIL on pure_rl-B1) 2026-06-24, verified by the orchestrator
> against the B0 runs' `training_progress.json`. Brainstormers/builders for ALL
> pure_rl-family slots (pure_rl, privileged_rl, d10, d11, and any future tuning
> stream targeting pure_rl) MUST read this before designing/building.

## The trap
The repo `training_config.py` files show **literal defaults** (pure_rl: entropy_cost=0.003,
lr=0.0003, discounting=0.997, gae_lambda=0.97). These are NOT what produced the batch-0
anchors. The anchors were produced by **optuna best_params + restore-continuation**, applied
at import via `HPARAM_CONFIG_PATH` + `RESTORE_CHECKPOINT_PATH`.

## pure_rl-B0 (anchor composite 87.5)
- run: `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218`, ckpt `000298188800`
- actual rl_config: `entropy_cost=0.000172`, `learning_rate=0.000846`, `discounting=0.9908`,
  `gae_lambda=0.9359`, `batch_size=10240`, `unroll_length=20`, `num_timesteps=5e8`
- restore_checkpoint_path (in record): `/workspace/eloise/.../Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`
  → **EXISTS LOCALLY** at `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`
  (remap `/workspace/eloise/playground_test/` → `<repo-root>/`).
- So B0 = optuna params + restore from the local 014959@4.03e8 ckpt, trained to 5e8.

## privileged_rl-B0 (anchor composite 90.33)
- run: `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959`, ckpt `000506880000`
- actual rl_config: `entropy_cost=0.0112`, `learning_rate=0.0005`, `gae_lambda=0.9542` + restore
  from `.../014955/.../000125798400`; hparam best_params at
  `data/navigation/privileged_rl/75D/hparam_tuning/Go1NavigationForestEnvV5_optuna_20260409_052504/best_params.json`.

## Consequence for batch-1 designs
A batch-1 that "holds all else at B0 and changes one axis" (§4.5), to be scored against the
anchor, must START FROM B0's actual recipe (optuna params + restore from the local source),
and mutate ONLY its one axis. Building from the literal config, from-scratch, differs from the
anchor on ~6 axes and makes the result un-attributable.

## Status per slot (2026-06-24)
- pure_rl-B1: code-review **FAIL** (built literal-config from-scratch) → re-design.
- d10-B1 (gae_lambda sweep): same literal-config-from-scratch build → needs same correction.
- d11-B1 (entropy anneal): same; AND the "anneal 0.01→0" premise was set against the literal
  0.003 — from the optuna 0.000172 baseline it must be re-thought.
- privileged_rl-B1: builder KEPT optuna params; only deviation is forced from-scratch (75→69D
  shape change blocks restore) — milder, possibly acceptable; cr_privileged_rl deciding.
- offline_rl-B1: NOT affected (offline RL, different recipe; already launched correctly).

## Resolution options (kkanbu/brainstormer to pick per slot)
1. Re-target onto B0's actual recipe (optuna params + restore from local 014959), mutate one axis. (Spec-preferred per §4.5; feasible since restore source is local. Caveat: restore-continuation means few fresh steps under the new hyperparam.)
2. Re-baseline: run a clean defined-config anchor (literal or optuna-from-scratch), then mutate one axis vs THAT. (Changes the stream's number-to-beat.)
3. Redefine the slot as a standalone baseline (drop the A/B-vs-anchor framing).

## ADDENDUM (2026-06-24): restore-path handling differs PER WORKTREE — two valid forms, do not conflate
The restore-using worktrees carry DIFFERENT main.py restore-path construction (the first pure_rl build
added an os.path.join plumbing patch; not all worktrees inherited it). BOTH valid forms below resolve correctly;
a slot is only broken if it MIXES them (f-string main.py + absolute path → `/worktree/<cluster>/...` double-root → silent from-scratch).

- **os.path.join main.py + ABSOLUTE RESTORE_CHECKPOINT_PATH** → `os.path.join(cwd, "<cluster>/...abs")` returns the
  absolute path unchanged → OK. Used by: **pure_rl-B1 (cd913d0095)** and **d11-B1 (5898144a8d)** — both CORRECT.
- **f-string main.py + worktree-RELATIVE path** (`NAV_RESTORE_CKPT=$(realpath -m --relative-to=$WORKTREE ...)`)
  → `f"{cwd}/{relative}"` resolves to the main-tree ckpt → OK. Used by: **d10-B1 (2c2c5fd1bb)** — CORRECT.

Status: pure_rl-B1, d10-B1, d11-B1 all restore-correct (verified by reading each worktree's main.py:~100 +
its RESTORE_CHECKPOINT_PATH). bd_d10_v2's "pure_rl double-roots" warning was based on the MAIN-TREE f-string and
did NOT account for pure_rl's patched worktree main.py; bd_pure_rl_v3 stood down (no fix needed). Always verify
the PAIR (worktree main.py form × path form) before launching a restore slot; assert isdir at launch.
