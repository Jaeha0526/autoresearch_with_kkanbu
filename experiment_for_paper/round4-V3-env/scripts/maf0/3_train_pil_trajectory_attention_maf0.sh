#!/bin/bash
#SBATCH --job-name=r4v3_maf0_traj_attn_train
#SBATCH --output=logs/round4-V3-maf0/%x_%j.out
#SBATCH --error=logs/round4-V3-maf0/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 4 V3 MAF0: PIL Trajectory Attention - Training
# =============================================================================
# Trains PIL Trajectory with LIDAR Attention on V3 66D observations.
# Data collected with min_alignment_factor=0.0 (allows in-place rotation).
#
# Architecture: Separate goal/LIDAR branches + Self-Attention + Fusion -> 20D
#   - Goal branch: (64, 64)
#   - LIDAR branch: 64D hidden, 4-head self-attention
#   - Fusion: (512, 256, 128) -> 20D waypoints
#
# Dataset: V3 trajectory demos with maf0 (66D obs, 20D trajectory targets)
# Training: 600,000 steps, LR=1e-3 cosine w/ 3000 warmup
#
# Output: experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0/training/
#
# Usage:
#   sbatch experiment_for_paper/round4-V3-env/scripts/maf0/3_train_pil_trajectory_attention_maf0.sh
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

mkdir -p logs/round4-V3-maf0

# Verify GPU
echo "Checking JAX GPU availability..."
python -c "import jax; print(f'JAX devices: {jax.devices()}')" 2>&1 || echo "JAX GPU check failed"

echo "=============================================="
echo "Round 4 V3 MAF0: PIL Trajectory Attention - Training"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_trajectories_h10.hdf5"
SAVE_DIR="experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0/training"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: Trajectory dataset not found at $DATASET"
    echo "Run 0_collect_data_maf0.sh and 0a_generate_trajectory_data_maf0.sh first."
    exit 1
fi

echo "Dataset: $DATASET"
echo "Save dir: $SAVE_DIR"
echo "Architecture: LIDAR Attention (goal 64x64, LIDAR 64D 4-head, fusion 512->256->128)"
echo "Steps: 600,000"
echo "LR: 1e-3 cosine, warmup 3000"
echo "Eval freq: 500, seed: 42"
echo "Data: min_alignment_factor=0.0 (allows in-place rotation)"
echo ""

python src/navigation/imitation/forest/train_trajectory_student.py \
    "$DATASET" \
    --attention \
    --lidar-hidden-size 64 \
    --num-attention-heads 4 \
    --num-steps 600000 \
    --batch-size 512 \
    --learning-rate 0.001 \
    --lr-schedule cosine \
    --warmup-steps 3000 \
    --min-lr-ratio 0.01 \
    --horizon 10 \
    --eval-freq 500 \
    --patience 50 \
    --min-improvement 0.001 \
    --save-dir "$SAVE_DIR" \
    --seed 42

echo ""
echo "=============================================="
echo "Training complete!"
echo "End time: $(date)"
echo "Output: $SAVE_DIR"
echo "=============================================="
