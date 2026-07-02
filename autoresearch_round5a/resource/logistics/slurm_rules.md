# SLURM job rules

Operational rules for writing SLURM scripts that run Round-2 experiments.
Adapted from Round-1 / Round-4 / Round-5 working scripts.

---

## 1. SBATCH header (required)

Every script must start with:

```bash
#!/bin/bash
#SBATCH --job-name=<short_unique_name>
#SBATCH --output=<log_path>/%x_%j.out
#SBATCH --error=<log_path>/%x_%j.err
#SBATCH --time=<HH:MM:SS>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:<type>:1          # typed gres REQUIRED (bare gpu:1 is REJECTED). Pick <type> by
                                     # live availability per resource/logistics/gpu_selection.md:
                                     # never v100; fast tier (nvidia_h200/h100/nvidia_l40s) preferred;
                                     # p100 OK but then go small + parallel (job array, <=16 GB/task).
#SBATCH --partition=gpu
```

- `--time` is **walltime cap**. **Estimate it from `state/timing_ledger.json`** — the maintainer records the actual duration of completed jobs by stream / phase / `gpu_type`; use the closest analog (same GPU type if possible — p100 runs ~2–4× longer than the fast tier) plus headroom. The rough ranges below are a fallback when no analog exists. Err toward generous; training rarely hurts for extra headroom. Rough guidance:
  - Data regeneration: a few hours
  - PIL training: several hours
  - PPO training: several hours to a day (long runs)
  - Density-sweep evaluation: several hours
- `--output` and `--error` must go under the experiment's log directory in `autoresearch_outputs_round5a/` (see \u00a74).
- `%x` = job name, `%j` = job id. Always include both in log filenames.

---

## 2. Environment setup (required, after cd into project root)

```bash
set -e
cd ${ROUND_ROOT}/worktrees/{stream}/B{N}-E1

# JAX + MuJoCo environment
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1

# CUDA + venv activation
module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
source ${VENV}/bin/activate

# JAX LD_LIBRARY_PATH (from main-tree venv)
VENV_SITE_PACKAGES="${VENV}/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"
```

Rationale:
- `venv` is **not** in the worktree (gitignored); always reference the main-tree venv by absolute path.
- `MUJOCO_GL=egl` is required for headless rendering on this cluster.
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.8` prevents JAX from OOMing the GPU.
- `cd` into the worktree so `src/` imports resolve from THIS experiment's code.

---

## 3. Path conventions in scripts

### Data paths (input) \u2014 absolute, to main tree

Training data must be referenced from the main tree because the lite_round5 branch does not carry it:

```bash
DATASET={project_root}/experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_trajectories_h10.hdf5
```

Always absolute, always under `{project_root}/experiment_for_paper/.../` or `{project_root}/data/...`.

### Locomotion checkpoint \u2014 absolute main-tree path

The frozen locomotion checkpoint lives in the main tree, NOT in the worktree (the `lite_round5` branch does not carry `example_data/`). Reference it by its absolute path:

```bash
LOCO_CKPT={project_root}/example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080
```

### Output paths \u2014 absolute, to autoresearch_outputs_round5a/

Every training / eval script writes under:

```bash
OUTPUT_DIR={outputs_root}/{stream}/B{N}
mkdir -p "$OUTPUT_DIR"/{training,eval,logs}
```

- Training outputs: `$OUTPUT_DIR/training/`
- Evaluation outputs: `$OUTPUT_DIR/eval/`
- Run logs: `$OUTPUT_DIR/logs/` (used in SBATCH `--output` / `--error`)

**Never write outputs inside the worktree.** The worktree stays at ~30 MB.

---

## 4. Sanity block (recommended at top of the script body)

```bash
mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/training" "$OUTPUT_DIR/eval"

echo "Checking JAX GPU availability..."
python -c "import jax; print(f'JAX devices: {jax.devices()}')" 2>&1 || echo "JAX GPU check failed"

echo "=============================================="
echo "<experiment title>"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""
```

Fail-fast pattern for missing inputs:

```bash
if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    exit 1
fi
```

---

## 5. Dependency chain pattern

Use `sbatch --parsable` to capture job IDs, then `--dependency=afterok:${JOB_ID}` to gate the next step:

```bash
# Optional data regeneration
if [ -f "$EXPECTED_DATA" ]; then
    TRAIN_JOB=$(sbatch --parsable scripts/01_train.sh)
else
    DATA_JOB=$(sbatch --parsable scripts/00_data_gen.sh)
    TRAIN_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} scripts/01_train.sh)
fi

EVAL_JOB=$(sbatch --parsable --dependency=afterok:${TRAIN_JOB} scripts/02_eval.sh)

echo "Submitted chain: data=${DATA_JOB:-skipped} train=${TRAIN_JOB} eval=${EVAL_JOB}"
```

Keep the chain linear unless there is a real reason to fan out.

---

## 6. Common failure modes to avoid

- **Forgetting `JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1`** \u2014 JAX will refuse to run on some driver/library combos without it.
- **Using relative data paths** \u2014 fails because the lite_round5 branch has no `data/` or `experiment_for_paper/data/*.hdf5`.
- **Writing outputs inside the worktree** \u2014 pollutes the lite_round5 branch and blows up disk.
- **`batch_size * unroll_length`** \u2014 navigation PPO's `batch_size` already incorporates unroll; do NOT multiply again.
- **Forgetting `PYTHONPATH`** to include `$(pwd)/src` \u2014 `from navigation import ...` will fail.
- **Putting the SLURM log path in the worktree** \u2014 SLURM will silently drop output if the dir doesn't exist when the job starts; always `mkdir -p` the log dir in the script body AND reference it from `autoresearch_outputs_round5a/`.

---

## 7. Hyperparameter policy

Unless the experiment's card **explicitly targets** a hyperparameter (e.g., slots 9-10 in Group D, or a card that says "sweep LR"), **reuse the previous best configuration for the paradigm**.

Prior bests (reference targets, cross-check against the card):

| Paradigm | Prior best config (use as default) |
|---|---|
| PIL-Trajectory | Attention + MAF0 + Hist3, LR 1e-3 cosine, batch 512, 600K steps |
| PIL-Control | Attention + MAF0 + Hist3, LR 1e-3 cosine, batch 512, 600K steps |
| PPO (pure RL) | V5 env, 1e9 steps, default V5 reward (velocity smoothing + collision penalty) |
| PPO (privileged) | V5 env, 1e9 steps, asymmetric actor-critic |
| Offline RL (IQL) | Expectile 0.7, temperature 3.0, LIDAR-Attention student |

If a card proposes a genuinely new paradigm or architecture, defaults may not exist \u2014 choose reasonable starting points based on prior-paradigm analogies and note the choice in `build_notes`.
