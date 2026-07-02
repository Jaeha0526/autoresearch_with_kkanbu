#!/bin/bash
#SBATCH --job-name=r5v5_iql_attn_train
#SBATCH --output=logs/round5-V5-iql/%x_%j.out
#SBATCH --error=logs/round5-V5-iql/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 5 V5: IQL + LIDAR Attention - Training
# =============================================================================
# V5-env analog of round3 IQL Attention. Same hyperparams as round3
# (iql_optimal_config.yaml), but trained on a V5-native A* trajectory dataset.
#
# Architecture: LIDARAttentionGaussianActor + LIDARAttentionDoubleQNetwork +
#               LIDARAttentionValueNetwork
#   - Goal branch: (64, 64)            [V5: goal_dim=2, auto-detected]
#   - LIDAR branch: 64D hidden, 4-head self-attention
#   - Fusion: actor [256, 256], critic [256, 256, 256], value [256, 256, 256]
#   - NOTE: V5's 9D action_history slot (obs[66:75]) is NOT consumed by the
#     IQL attention extractor — currently the LIDARAttentionDoubleQ /
#     LIDARAttentionValue / LIDARAttentionGaussianActor wrappers don't plumb
#     action_history_dim through. Plumbing it would require touching three
#     network classes; for the May-7 paper deadline we accept that the
#     attention IQL ignores action history. The MLP IQL variant (sister
#     script) sees the full 75D obs and so implicitly does use it.
#
# Dataset: V5 A* trajectory dataset (75D obs + 20D A*-planned trajectories)
#   experiment_for_paper/round5-V5-env/data/astar_demos_30x30_v5_maf0_trajectories_iql.hdf5
#   Built by `create_astar_trajectory_dataset.py` from the FIXED-actionhist V5
#   with-positions dataset (raw action history, V3-style convention).
#
# Output: experiment_for_paper/round5-V5-env/offline_rl_attention/training/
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

mkdir -p logs/round5-V5-iql

echo "Checking JAX GPU..."
python -c "import jax; print(f'JAX devices: {jax.devices()}')" 2>&1 || echo "JAX GPU check failed"

echo "=============================================="
echo "Round 5 V5: IQL + LIDAR Attention - Training"
echo "=============================================="
echo "Start: $(date)  Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round5-V5-env/data/astar_demos_30x30_v5_maf0_trajectories_iql.hdf5"
SAVE_DIR="experiment_for_paper/round5-V5-env/offline_rl_attention/training"
CONFIG="src/navigation/training/offline_rl/experiments/iql_optimal_config.yaml"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: V5 IQL dataset not found at $DATASET"
    echo "       Generate it first with create_astar_trajectory_dataset.py"
    exit 1
fi

echo "Dataset: $DATASET"
echo "Config:  $CONFIG"
echo "Save:    $SAVE_DIR"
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
echo "Training complete!  End: $(date)"
echo "Output: $SAVE_DIR"
echo "=============================================="
