# Batch-0 Anchor Re-Eval — Hand-off Runbook (cluster/VPN work)

> **HISTORICAL (2026-06-27).** The batch-0 anchors are **finalized** in
> `state/anchors/*.json`. `seed_batch0.py` (+ its test) was moved out of `tools/`
> to `round5_preparation/` (see `round5_preparation/seed_batch0_NOTE.md`); the
> `autoresearch_round5{a,b}/tools/seed_batch0.py` paths below no longer exist.
> `pil_control` / `pil_trajectory` / `offline_rl` were **re-anchored on the unified
> `evaluator.py` path** (seed 2024, k=0, 6-density) and written directly into
> `state/anchors/` — so **do NOT re-run the generator** to "upgrade" them; that
> would revert pil/offline to stale numbers. Kept for provenance only.

**Audience:** a teammate with Caltech HPC (VPN) access who will run the GPU
re-evals that upgrade the *provisional* Round-5 batch-0 anchors to final.
**You do not need to understand the whole R5 program** — just run the evals
below at the standard condition and re-run one tool.

**Companion checklist:** `autoresearch_round5a/state/batch0_vpn_queue.md` (tick the
boxes there as you finish each item).

---

## Kickoff prompt (paste into a Claude session on a GPU/VPN node)

Run from a checkout that has the batch-0 artifacts (i.e. `main`), on a GPU
partition node with cluster access. Then paste:

```
You are upgrading the Round 5 batch-0 anchors. Read and execute
autoresearch_round5a/state/batch0_handoff_runbook.md end to end. Honor the §2
guardrails (circle_radius=0.3, the 6 densities, determinism flags, seed 2024) and
do NOT add training seeds (§6). Run the §3 evals — pure_rl & privileged_rl: only
δ=0.12; pil_control & pil_trajectory: only the 5 non-0.04 densities, reusing the
existing 0.04 — then the §5 finalize loop after each, and tick the boxes in
state/batch0_vpn_queue.md. Before launching jobs, resolve the two §7 gaps (the
pure/priv eval entrypoint; widening the PIL config's intensities) against how the
originals were run. Stop and report if any anchor doesn't flip to
provisional=false, or if a number is wildly off the §3 expectations.
```

Like the launch prompt, this is short on purpose — the substance is in this
runbook; the prompt only assigns the role, points here, and says "go." Everything
below is what that session will follow.

---

## 0. Background (1 paragraph)

Each of the 5 R5 paradigm streams has a "batch-0" anchor in
`autoresearch_round5a/state/anchors/{stream}.json` — the metrics the autoresearch
loop tries to beat. Four were seeded from existing partial evals and are flagged
`"provisional": true`. Your job: run the missing evals **at the standard
condition**, drop the results where the seeding tool reads them, re-run the tool,
and confirm the anchors flip to `"provisional": false`. `offline_rl` is already
final (3-seed, 6/6) — leave it unless you want local weights (§4, optional).

## 1. Prerequisites

- Repo checked out on branch **`r5-batch0`** at the tip that contains this file.
- On a **GPU partition** node (not just the login node).
- `data/imitation/` bundle present if you retrain (see CLAUDE.md HF download); not
  needed for the eval-only tasks.
- The `pure_rl`/`privileged_rl` checkpoints are **local** (paths below). The
  `pil_control`/`pil_trajectory` checkpoints are **cluster-side** under
  `<cluster>/.../v3_vs_v5/...` (paths below) — confirm they're reachable.

## 2. The four non-negotiable guardrails

If any of these drift, your number is **not comparable** to the seeded anchor and
must be re-run.

1. **Standard condition: `circle_radius = 0.3`**, room **30×30**,
   `max_obstacles = 300`, default goal distribution. Do **NOT** use the
   `room_size/` / `circle_radius = 1.0` regime — that is a harder generalization
   variant and produced the stale low numbers in the old V5-vs-V3 analysis.
2. **Six densities:** `0.01 0.02 0.04 0.08 0.12 0.16`. (pure/priv only need the
   missing `0.12`; PIL needs all six.)
3. **Determinism flags ON** (per CLAUDE.md and `eval_cell.sh`):
   ```bash
   export MUJOCO_GL=egl            # GPU partition; login node may use osmesa
   export PYOPENGL_PLATFORM=egl
   export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
   export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
   export JAX_DEFAULT_MATMUL_PRECISION=highest
   ```
   (~2× wall-clock; gives bit-identical reruns.)
4. **Match the original eval RNG/size:** `seed = 2024`. Minimum to fill the gap =
   the original size (≈100 episodes/density: the generalizability runs used
   `num_envs=10 × num_episodes_per_env=10`). For **paper-grade CIs**, run **3
   seeds** (e.g. 1, 42, 7) and more episodes — see §6.

Always `source activate.sh` from repo root first.

---

## 3. The eval tasks

### 3A. pure_rl — fill density 0.12

- Checkpoint (local):
  `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800`
- Harness: `python src/navigation/main.py evaluate <config>` — the evaluator
  loops over `EVAL_CONFIG.intensities` (see `src/navigation/main.py:674–772`).
- Make a one-off eval config (copy `src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/evaluation_config.py`) and set:
  - `navigation_checkpoint = "data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800"`
  - `intensities = [0.12]`  (and `room_sizes = []`, `shape_configs = []`, `circle_radii = []` so only the density loop runs)
  - `circle_radius = 0.3`, `room_xdim = 30`, `room_ydim = 30`, `max_obstacles = 300`, `seed = 2024`
  - `results_dir = "experiment_for_paper/round5-V5-env/generalizability/pure_rl_20260409_164236/density"`
    (so the new `intensity_0_12/metrics.json` lands **in the same dir the seeding tool already reads**)
- Run with the §2.3 determinism env vars exported.
- **Expected:** a new `experiment_for_paper/round5-V5-env/generalizability/pure_rl_20260409_164236/density/intensity_0_12/metrics.json` with `metrics.success_rate` a fraction in [0,1].

### 3B. privileged_rl — fill density 0.12

Same as 3A with:
- Checkpoint (local):
  `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000`
- Base config: `src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/evaluation_config.py`
- `results_dir = "experiment_for_paper/round5-V5-env/generalizability/privileged_rl_20260409_164235/density"`
- **Expected:** `.../privileged_rl_20260409_164235/density/intensity_0_12/metrics.json`.

### 3C. pil_control — full 6-density sweep

- Checkpoint (cluster): `<cluster>/.../v3_vs_v5/control_v3/bc_training_20260605_124617/checkpoints/best`
  (the V3-env BC control checkpoint; same one `eval_cell.sh CELL=control_v3` used).
- Config: `src/navigation/configs/Go1NavigationForestEnvV3/pil_control/eval_v3_vs_v5_d04.py`.
  It currently has `intensities=[0.04]`. **You only need the 5 missing densities** —
  set `intensities=[0.01, 0.02, 0.08, 0.12, 0.16]` and keep the existing
  `eval_out/control_v3/density/intensity_0_04/metrics.json` (it was produced by
  this same `eval_cell.sh` condition — determinism on, seed 2024, radius 0.3 — so
  it's consistent to reuse). Keep `circle_radius=0.3`, `pil_mode=True`,
  `policy_type="velocity"`, the V3/66D obs, seed 2024; fill `navigation_checkpoint`
  to the cluster `best` path above.
  - *Optional (provenance hygiene):* set the full
    `intensities=[0.01,0.02,0.04,0.08,0.12,0.16]` to re-run all six in one job, so
    every density shares one code/config/seed. With the determinism flags the
    re-run of 0.04 comes out bit-identical, so this only costs ~1/6 extra time.
- Easiest run path: `CELL=control_v3 sbatch round5_preparation/v3_vs_v5/scripts/eval_cell.sh`
  (it already exports the determinism flags, sources activate.sh, sed-fills the
  checkpoint, and writes to `round5_preparation/v3_vs_v5/eval_out/control_v3/...`).
  Just make sure the config it points at has the 6-density `intensities` list.
- **Expected:** `round5_preparation/v3_vs_v5/eval_out/control_v3/density/intensity_0_{01,02,04,08,12,16}/metrics.json` (6 files).

### 3D. pil_trajectory — full 6-density sweep

Same as 3C with:
- Checkpoint (cluster): `<cluster>/.../v3_vs_v5/trajectory_v3/bc_trajectory_training_20260606_154503/checkpoints/best`
- Config: `src/navigation/configs/Go1NavigationForestEnvV3/pil_trajectory/eval_v3_vs_v5_d04.py`
  → set `intensities=[0.01,0.02,0.08,0.12,0.16]` (5 missing; reuse the existing
  `eval_out/trajectory_v3/density/intensity_0_04/metrics.json`), or the full six for
  one-clean-sweep provenance. Keep `policy_type="trajectory"`,
  `trajectory_config.trajectory_scale=5.0`, `trajectory_horizon=10`.
- Run: `CELL=trajectory_v3 sbatch round5_preparation/v3_vs_v5/scripts/eval_cell.sh`.
- **Expected:** `round5_preparation/v3_vs_v5/eval_out/trajectory_v3/density/intensity_0_*/metrics.json` (6 files).

---

## 4. (Optional) offline_rl — materialize a local checkpoint

The `offline_rl` anchor is already final (3-seed, 6/6, real CI); skip unless you
want local weights. To make them: retrain the f21 recipe then re-eval.
- Train: `train_offline_rl.py` with the f21 recipe (IQL, A\*-`path_following`,
  attention, `--action-history-dim 0`, stability fix `log_std_min=-5` + policy
  grad-clip 1.0, dataset `astar_traj_frac_f21.hdf5`). See
  `experiment_for_paper/round5-V5-env/offline_rl_mixed_quality/scripts/k0_sweep.sh`.
- Eval: the 6-density loop in that same script
  (`eval_offline_rl.py ... --obstacle-intensity $D` over the six densities).
- **Note:** the stability fix lives on branch `exp-iql-stability` — confirm it's
  merged before retraining, or the run may collapse (this is why we seeded from
  existing JSONs instead).

---

## 5. Finalize — turn results into final anchors

After **each** task above, upgrade the anchor in place. This needs a tiny edit to
the seeding tool's source wiring, then a re-run.

In `autoresearch_round5a/tools/seed_batch0.py`, function `collect()`:

- **For pure_rl / privileged_rl (after 3A/3B):** change the density list those two
  streams iterate from the 5-density `pres5` (which excludes `0.12`) to the full
  `ALL_DENSITIES`. (The new `intensity_0_12/metrics.json` now exists in the dir
  `_gen_metrics(...)` already points at, so no path change is needed — only
  widening the loop to include `0.12`.)
- **For pil_control / pil_trajectory (after 3C/3D):** change their entries from the
  single-density `_v3("control_v3")` / `_v3("trajectory_v3")` helper (which reads
  only `intensity_0_04`) to read all six densities from
  `round5_preparation/v3_vs_v5/eval_out/{control_v3,trajectory_v3}/density/intensity_0_{dd}/metrics.json`
  — i.e. mirror the `_gen_metrics` 6-density pattern but rooted at `eval_out/`.

Then regenerate and check:
```bash
source activate.sh
python autoresearch_round5a/tools/seed_batch0.py --write          # rewrites state/anchors/*.json
python -m pytest autoresearch_round5a/tools/test_seed_batch0.py -q # expect 7 passed
```
Confirm the upgraded anchors:
```bash
python - <<'PY'
import json
for s in ("pure_rl","privileged_rl","pil_control","pil_trajectory"):
    a=json.load(open(f"autoresearch_round5a/state/anchors/{s}.json"))
    print(s, "provisional=",a["provisional"], "densities=",a["densities_present"], "composite=",round(a["composite_weighted"],1))
PY
```
**Acceptance per task:** the stream you just upgraded shows `provisional=False` and
`densities_present` = all six (`['0.01','0.02','0.04','0.08','0.12','0.16']`).

Commit (one commit per upgraded stream is fine):
```bash
git add autoresearch_round5a/state/anchors autoresearch_round5a/tools/seed_batch0.py \
        experiment_for_paper/round5-V5-env/generalizability round5_preparation/v3_vs_v5/eval_out
git commit -m "R5 batch-0: upgrade <stream> anchor to final 6-density"
```
Then tick the box in `autoresearch_round5a/state/batch0_vpn_queue.md`.

## 6. Seeds — leave the batch-0 anchors single-seed (by design)

**Do NOT try to turn these into 3-seed anchors.** Per the project decision
(program.md §4.4), the four single-checkpoint anchors **stay `single_seed`** —
they are provisional baselines-to-beat. Three-seed rigor is restored by **batch-1**
of the loop, which *modifies the batch-0 recipe* and runs the full 1+2 protocol
(program.md §4.5). So your job here is only the **6-density fills in §3** (each
anchor single-seed but a full composite); you do not retrain or run multi-seed.

Two reasons this matters, so nobody "helpfully" adds seeds:
- The R5 protocol's 3 seeds are **training** seeds (a full retrain each). Re-running
  the *same* checkpoint under different `eval_cell.sh SEED=` values gives only
  *eval*-RNG variance — it does **not** satisfy §4.4 and would mislabel a degenerate
  CI as real. (This is why `offline_rl`, whose 3 seeds *are* separate training runs,
  is the only non-single-seed anchor.)
- A true 3-training-seed anchor would require retraining each policy 3× — explicitly
  out of scope; batch-1 covers that ground by improving on the baseline.

## 7. If something doesn't match

- Numbers wildly different from the seeded anchors' @0.04 (pure_rl 96, priv 99,
  pil_control 95, pil_trajectory 83)? First suspect **guardrail 1** (you're on the
  `circle_radius=1.0` / room_size path) or missing determinism flags (guardrail 3).
- `main.py evaluate` not iterating densities? Ensure `intensities` is set and
  `room_sizes`/`shape_configs` are empty (it has separate loops for each).
- Ping the repo owner; the design rationale is in
  `docs/superpowers/specs/2026-06-20-r5-human-seeded-batch0-design.md` (§4.3, §8).
