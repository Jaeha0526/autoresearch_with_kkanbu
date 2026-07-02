#!/bin/bash
#SBATCH --job-name=r5v5_iql_mlp_ln_train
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
# Round 5 V5: IQL (vanilla MLP) + LayerNorm - Training (retry)
# =============================================================================
# Retry of the V5 IQL-MLP training (job 63506985 diverged - val loss went UP
# from random init and oscillated ±100x in Q-values; classic offline-RL
# Q-divergence). Diagnosis (see V5_BC_DATASET_BUG.md addendum): V5's 75D obs
# has a wide-scale tail at obs[66:75] (raw action history ~[-0.75, 1.5]) vs
# the unit-scaled goal/LIDAR dims, which dominates an unnormalized MLP's
# input and destabilizes the Q-network.
#
# Fix: --use-layer-norm. Adds LayerNorm between MLP layers in the actor,
# critic, and value networks. Standard stabilizer for offline-RL critics
# (Kostrikov et al. 2021, Kumar et al. 2020).
#
# All other hyperparams identical to the failed run.
#
# Output: experiment_for_paper/round5-V5-env/offline_rl_layernorm/training/
#         (separate dir from the failed run so it can be diffed)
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

echo "=============================================="
echo "Round 5 V5: IQL (MLP + LayerNorm) - Training"
echo "=============================================="
echo "Start: $(date)  Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round5-V5-env/data/astar_demos_30x30_v5_maf0_trajectories_iql.hdf5"
SAVE_DIR="experiment_for_paper/round5-V5-env/offline_rl_layernorm/training"
CONFIG="src/navigation/training/offline_rl/experiments/iql_optimal_config.yaml"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: V5 IQL dataset not found at $DATASET"
    exit 1
fi

echo "Dataset: $DATASET"
echo "Config:  $CONFIG"
echo "Save:    $SAVE_DIR"
echo "Fix:     --use-layer-norm (stabilize MLP critic/value/actor)"
echo ""

python src/navigation/training/offline_rl/train_offline_rl.py \
    "$DATASET" \
    --config "$CONFIG" \
    --use-layer-norm \
    --save-dir "$SAVE_DIR" \
    --eval-freq 10000

echo ""
echo "=============================================="
echo "Training complete!  End: $(date)"
echo "Output: $SAVE_DIR"
echo "=============================================="
