# RL environment fix — isolated `venv_rl` (brax 0.13.0 + jax 0.8.1)

> Written 2026-06-28 (manual human+assistant intervention while the loop was paused).
> Supersedes nothing; READ THIS before touching any RL (PPO `main.py`) stream's env.

## What broke
All brax-PPO trains (streams using `python src/navigation/main.py train ppo`) crashed
at startup (~40 s) in `brax/training/agents/ppo/train.py:756`:
`AttributeError: jax.device_put_replicated is deprecated ...` — the **shared `venv`**
had **jax 0.10.1**, which REMOVED `device_put_replicated`, but **brax 0.14.2**'s PPO
trainer is built on the old pmap API. Proven on jobs 64644240 (pure_rl) + 64644242
(privileged_rl). The shared `venv` has been incompatible for PPO since it was built.

NOT affected: the supervised/offline streams (pil_*, offline_rl, d07, d09 — `train_*_student.py`
/ `train_offline_rl.py`). They run fine on the shared venv (pil_traj-B1 completed cleanly).

## The fix
A **separate** venv was built so the 5 healthy streams' shared `venv` is untouched:
- Path: `<repo-root>/venv_rl`
- Combo (<user>-confirmed): **brax==0.13.0, jax==0.8.1, jaxlib==0.8.1, jax-cuda12-plugin/pjrt==0.8.1**,
  flax 0.12.6, optax 0.2.8, orbax-checkpoint 0.12.1, mujoco/mjx 3.10.0, playground 0.0.5.
- Built with the **shared-FS spack python** (`/central/software9/.../python-3.11.6/...`),
  NOT `/usr/bin/python3.11` (login-node-local; breaks on compute nodes).
- GPU-validated on a V100: `device_put_replicated` + `pmap`+`psum` PASS.

The **6 RL streams' `01_train.sh` + `02_eval.sh`** (pure_rl, privileged_rl, d06, d08, d10, d11)
were edited: `VENV="$PROJECT_ROOT/venv"` → `VENV="$PROJECT_ROOT/venv_rl"`. (B1 only.)

## Current job state (as of handoff)
- Submitted & queued: pure_rl (train 64644798 → eval 64644799), privileged_rl (64646004→05), d06 (64646006→07).
- **HELD (not yet submitted): d08, d10, d11** — pending confirmation that brax 0.13.0 cleanly
  restores the 014959 checkpoint (see caveat). Original doomed jobs were cancelled.

## CAVEATS for the loop / debugger
1. **Restore-continuation streams = pure_rl, d08, d10, d11** restore
   `.../Go1NavigationForestEnvV5_20260409_014959/.../000402739200` on brax **0.13.0** — UNVERIFIED.
   If they fail during restore (e.g. `RunningStatisticsState` schema / `std_eps` / `count` dict),
   that is an **ENV-level (brax-version) issue, NOT ALGO** — do **not** count it toward the
   5-ALGO skip cap and do **not** abandon the stream; it needs an env/restore-compat fix.
   from-scratch RL = privileged_rl, d06 (only needed the device_put_replicated fix; validated).
2. **Future batches (B2+):** experiment-builder generates scripts with `VENV=$PROJECT_ROOT/venv`
   (shared, broken for RL). Any new brax-PPO build MUST be repointed to `venv_rl`
   (or the shared venv's jax must be fixed). Fix at the builder/template level.
3. Do NOT "repair" the shared `venv` by downgrading its jax — that would break the 5 healthy
   supervised/offline streams (flax 0.12.7 needs new jax). Isolation is deliberate.
