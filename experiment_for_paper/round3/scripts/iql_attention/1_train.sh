#!/bin/bash
#SBATCH --job-name=r3_iql_attn_train
#SBATCH --output=logs/round3/%x_%j.out
#SBATCH --error=logs/round3/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 3: IQL + LIDAR Attention - Training
# =============================================================================
# Trains IQL (Implicit Q-Learning) with LIDAR attention architecture
# using V2 (69D) trajectory demonstrations with path-following reward.
#
# Architecture: LIDARAttentionGaussianActor + LIDARAttentionDoubleQNetwork
#               + LIDARAttentionValueNetwork
#   - Goal branch: (64, 64)
#   - LIDAR branch: 64D hidden, 4-head self-attention
#   - Fusion: actor [256, 256], critic [256, 256, 256], value [256, 256, 256]
#
# Dataset: V2 trajectory demonstrations (69D observations + trajectory targets)
# Output: experiment_for_paper/round3/offline_rl_attention/training/
#
# Usage:
#   sbatch experiment_for_paper/round3/scripts/iql_attention/1_train.sh
# =============================================================================

set -e
cd <repo-root>

# Environment setup
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1

# Load CUDA and activate venv
module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
source venv/bin/activate

# CUDA library paths for JAX
VENV_SITE_PACKAGES="venv/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH}"
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

mkdir -p logs/round3

# Verify GPU
echo "Checking JAX GPU availability..."
python -c "import jax; print(f'JAX devices: {jax.devices()}')" 2>&1 || echo "JAX GPU check failed"

echo "=============================================="
echo "Round 3: IQL + LIDAR Attention - Training"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round3/data/astar_demos_30x30_v2_trajectories_iql.hdf5"
SAVE_DIR="experiment_for_paper/round3/offline_rl_attention/training"
CONFIG="src/navigation/training/offline_rl/experiments/iql_optimal_config.yaml"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    exit 1
fi

echo "Dataset: $DATASET"
echo "Config: $CONFIG"
echo "Save dir: $SAVE_DIR"
echo "Architecture: LIDAR Attention (Actor + Critic + Value)"
echo ""

python src/navigation/training/offline_rl/train_offline_rl.py \
    "$DATASET" \
    --config "$CONFIG" \
    --attention \
    --lidar-hidden-size 64 \
    --num-attention-heads 4 \
    --save-dir "$SAVE_DIR" \
    --eval-freq 10000

echo ""
echo "=============================================="
echo "Training complete!"
echo "End time: $(date)"
echo "Output: $SAVE_DIR"
echo "=============================================="
