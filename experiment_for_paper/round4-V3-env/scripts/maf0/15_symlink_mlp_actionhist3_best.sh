#!/bin/bash
#SBATCH --job-name=r4v3_maf0_mlp_ahist3_sym
#SBATCH --output=logs/round4-V3-maf0/%x_%j.out
#SBATCH --error=logs/round4-V3-maf0/%x_%j.err
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Create symlink from timestamped training dir to checkpoints/best
# =============================================================================

set -e
cd <repo-root>

TRAIN_BASE="experiment_for_paper/round4-V3-env/pil_trajectory_maf0_actionhist3/training"

echo "=============================================="
echo "Creating symlink for MLP action history K=3 model"
echo "=============================================="

LATEST_DIR=$(ls -dt "${TRAIN_BASE}"/bc_trajectory_training_* 2>/dev/null | head -1)

if [ -z "$LATEST_DIR" ]; then
    echo "ERROR: No training directory found in ${TRAIN_BASE}"
    exit 1
fi

echo "Found training dir: $LATEST_DIR"

if [ ! -d "${LATEST_DIR}/checkpoints/best" ]; then
    echo "ERROR: No best checkpoint found at ${LATEST_DIR}/checkpoints/best"
    echo "Available checkpoints:"
    ls -la "${LATEST_DIR}/checkpoints/" 2>/dev/null || echo "  (none)"
    exit 1
fi

mkdir -p "${TRAIN_BASE}/checkpoints"
ln -sfn "$(realpath "${LATEST_DIR}/checkpoints/best")" "${TRAIN_BASE}/checkpoints/best"

echo "Symlink created:"
echo "  ${TRAIN_BASE}/checkpoints/best -> $(readlink -f "${TRAIN_BASE}/checkpoints/best")"
echo ""
echo "=============================================="
echo "Symlink complete!"
echo "=============================================="
