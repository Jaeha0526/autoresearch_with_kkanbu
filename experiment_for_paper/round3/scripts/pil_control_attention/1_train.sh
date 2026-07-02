#!/bin/bash
#SBATCH --job-name=r3_pil_ctrl_attn_train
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
# Round 3: PIL Control + LIDAR Attention - Training
# =============================================================================
# Trains a velocity control student policy with LIDAR attention architecture
# using behavioral cloning on V2 (69D) demonstrations.
#
# Architecture: LIDARAttentionControlNetwork
#   - Goal branch: (64, 64)
#   - LIDAR branch: 64D hidden, 4-head self-attention
#   - Fusion: [512, 512, 256, 128] -> 3D velocity
#
# Dataset: V2 environment demonstrations (69D observations)
# Output: experiment_for_paper/round3/pil_control_attention/training/
#
# Usage:
#   sbatch experiment_for_paper/round3/scripts/pil_control_attention/1_train.sh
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
echo "Round 3: PIL Control + LIDAR Attention - Training"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round3/data/astar_demos_30x30_v2.hdf5"
SAVE_DIR="experiment_for_paper/round3/pil_control_attention/training"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    exit 1
fi

echo "Dataset: $DATASET"
echo "Save dir: $SAVE_DIR"
echo "Architecture: LIDAR Attention Control"
echo ""

python src/navigation/imitation/forest/train_forest_student.py \
    "$DATASET" \
    --config src/navigation/configs/paper/pil_control_training.yaml \
    --attention \
    --lidar-hidden-size 64 \
    --num-attention-heads 4 \
    --learning-rate 1e-3 \
    --lr-schedule cosine \
    --warmup-steps 1000 \
    --save-dir "$SAVE_DIR"

echo ""
echo "=============================================="
echo "Training complete!"
echo "End time: $(date)"
echo "Output: $SAVE_DIR"
echo "=============================================="
