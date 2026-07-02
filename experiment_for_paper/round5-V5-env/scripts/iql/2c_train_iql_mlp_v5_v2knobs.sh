#!/bin/bash
#SBATCH --job-name=r5v5_iql_mlp_v2knobs_train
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
# Round 5 V5: IQL (vanilla MLP) with V2's working hyperparams - Training (retry)
# =============================================================================
# Retry of the V5 IQL-MLP training (job 63506985 diverged: val loss went UP
# from random init, Q-values oscillated ±300 between consecutive evals).
#
# Diagnosis from comparing training_summary.json across:
#   * V2 IQL MLP  (round3, Feb 6, 2026)  — converged, val 2.05 final
#   * V2 IQL Attn (round3, Feb 7, 2026)  — converged, val 58 final
#   * V5 IQL MLP  (May 6, 2026)          — DIVERGED
#   * V5 IQL Attn (May 6, 2026)          — converged, val 58 final
#
# The only IQL MLP that ever worked in this codebase (V2) had two stabilizers
# that the V5 run dropped:
#   - discount γ = 0.95   (V5 used 0.99)         — shrinks bootstrap horizon
#   - critic_weight_decay = 1e-4 (V5 used 0.0)   — L2 reg on critic weights
# V5 IQL Attn worked with γ=0.99 + no weight decay → attention is robust to
# missing stabilizers but MLP is not (consistent with IQL paper / common
# offline-RL practice).
#
# This retry restores V2 IQL MLP's exact hyperparams. NOT a new invention —
# just rolling back to the config that the working V2 MLP actually used.
#
# Output: experiment_for_paper/round5-V5-env/offline_rl_v2knobs/training/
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

echo "Checking JAX GPU..."
python -c "import jax; print(f'JAX devices: {jax.devices()}')" 2>&1 || echo "JAX GPU check failed"

echo "=============================================="
echo "Round 5 V5: IQL (MLP, V2 knobs) - Training"
echo "=============================================="
echo "Start: $(date)  Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

DATASET="experiment_for_paper/round5-V5-env/data/astar_demos_30x30_v5_maf0_trajectories_iql.hdf5"
SAVE_DIR="experiment_for_paper/round5-V5-env/offline_rl_v2knobs/training"
CONFIG="src/navigation/training/offline_rl/experiments/iql_optimal_config.yaml"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: V5 IQL dataset not found at $DATASET"
    exit 1
fi

echo "Dataset: $DATASET"
echo "Config:  $CONFIG (overridden via CLI to match V2 IQL MLP)"
echo "Save:    $SAVE_DIR"
echo "Knobs:   --discount 0.95 --critic-weight-decay 1e-4 --num-steps 1000000"
echo ""

python src/navigation/training/offline_rl/train_offline_rl.py \
    "$DATASET" \
    --config "$CONFIG" \
    --discount 0.95 \
    --critic-weight-decay 1e-4 \
    --num-steps 1000000 \
    --save-dir "$SAVE_DIR" \
    --eval-freq 10000

echo ""
echo "=============================================="
echo "Training complete!  End: $(date)"
echo "Output: $SAVE_DIR"
echo "=============================================="
