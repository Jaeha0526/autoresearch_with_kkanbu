#!/bin/bash
#SBATCH --job-name=exp_B{N}-C{S}_train
#SBATCH --output={outputs_root}/{stream}/B{N}/logs/%x_%j.out
#SBATCH --error={outputs_root}/{stream}/B{N}/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_h200:1   # DEFAULT (fast tier). CHOOSE the type live per resource/logistics/gpu_selection.md: never v100; p100 OK but then small+parallel (job array). Bare gpu:1 is REJECTED.
#SBATCH --partition=gpu

# =============================================================================
# TEMPLATE — Offline RL (IQL) training
# =============================================================================
# Default: IQL with expectile 0.7, temperature 3.0, LIDAR-Attention student.
# Swap to CQL / TD3+BC by changing the algorithm flag and config.
# NOTE: expert-only data starves offline RL of contrastive signal. Cards that
# use offline RL should usually pair it with mixed-quality or failure-augmented
# data \u2014 see logistics/resource/offline_rl_distribution_constraint.md.
# =============================================================================

set -e

WORKTREE={project_root}/autoresearch_round5b/worktrees/{stream}/B{N}-E1
OUTPUT_DIR={outputs_root}/{stream}/B{N}
DATASET={project_root}/experiment_for_paper/round3/data/astar_demos_30x30_v2_trajectories_iql.hdf5
CONFIG=src/navigation/training/offline_rl/experiments/iql_optimal_config.yaml

cd "$WORKTREE"
mkdir -p "$OUTPUT_DIR"/{training,eval,logs}

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
source {venv}/bin/activate

VENV_SITE_PACKAGES="{venv}/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

echo "Checking JAX GPU..."
python -c "import jax; print(jax.devices())" || exit 1
echo "Start: $(date)  Node: $(hostname)"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    exit 1
fi

python src/navigation/training/offline_rl/train_offline_rl.py \
    --dataset "$DATASET" \
    --config "$CONFIG" \
    --save-dir "$OUTPUT_DIR/training" \
    --seed 42

echo "End: $(date)  Output: $OUTPUT_DIR/training"
