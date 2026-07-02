#!/bin/bash
#SBATCH --job-name=exp_B{N}-C{S}_train
#SBATCH --output={outputs_root}/{stream}/B{N}/logs/%x_%j.out
#SBATCH --error={outputs_root}/{stream}/B{N}/logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_h200:1   # DEFAULT (fast tier). CHOOSE the type live per resource/logistics/gpu_selection.md: never v100; p100 OK but then small+parallel (job array). Bare gpu:1 is REJECTED.
#SBATCH --partition=gpu

# =============================================================================
# TEMPLATE — Online RL (privileged PPO / asymmetric actor-critic) on V5
# =============================================================================
# Default: V5 privileged_rl config (actor sees LIDAR; critic sees privileged
# obstacle info). 1e9 steps. Change only if the card dictates.
# =============================================================================

set -e

WORKTREE={project_root}/autoresearch_round5a/worktrees/{stream}/B{N}-E1
OUTPUT_DIR={outputs_root}/{stream}/B{N}
CONFIG=src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py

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

python src/navigation/main.py train ppo "$CONFIG" \
    --save-dir "$OUTPUT_DIR/training" \
    --seed 42

echo "End: $(date)  Output: $OUTPUT_DIR/training"
