#!/bin/bash
#SBATCH --job-name=r4v3_maf0_attn_ahist3_train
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
# Round 4 V3 MAF0: PIL Trajectory Attention + Action History (K=3) - Training
# =============================================================================
# Same as pil_trajectory_attention_maf0 but with 3-step action history appended
# to observations (66D -> 75D). The policy sees its last 3 velocity commands to
# break oscillatory indecision at high obstacle densities.
#
# Architecture: LIDAR Attention + Action History branch (32D MLP)
#   - Goal branch: (64, 64)
#   - LIDAR branch: 64D hidden, 4-head self-attention
#   - Action history branch: 9D -> 32D
#   - Fusion: (512, 256, 128) -> 20D waypoints
#
# Dataset: V3 trajectory demos with maf0 + action history (75D obs, 20D targets)
# Training: 600K steps, LR=1e-3 cosine w/ 3000 warmup (matches MAF0 attention)
#
# Output: experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0_actionhist3/training/
# =============================================================================

set -e
cd <repo-root>

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
source venv/bin/activate

VENV_SITE_PACKAGES="venv/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH}"
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

mkdir -p logs/round4-V3-maf0

echo "Checking JAX GPU availability..."
python -c "import jax; print(f'JAX devices: {jax.devices()}')" 2>&1 || echo "JAX GPU check failed"

echo "=============================================="
echo "Round 4 V3 MAF0: PIL Trajectory Attention + Action History (K=3)"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_trajectories_h10_actionhist3.hdf5"
SAVE_DIR="experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0_actionhist3/training"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: Action history dataset not found at $DATASET"
    echo "Run augment_trajectory_with_action_history.py first."
    exit 1
fi

echo "Dataset: $DATASET"
echo "Save dir: $SAVE_DIR"
echo "Architecture: LIDAR Attention + Action History (K=3)"
echo "Steps: 600,000"
echo "LR: 1e-3 cosine, warmup 3000"
echo "Batch size: 512"
echo "Eval freq: 500, seed: 42"
echo ""

python src/navigation/imitation/forest/train_trajectory_student.py \
    "$DATASET" \
    --attention \
    --action-history-k 3 \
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
    --val-split 0.001 \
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
