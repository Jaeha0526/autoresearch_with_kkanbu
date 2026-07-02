#!/bin/bash
#SBATCH --job-name=r4v3_maf0_ahist3_symlink
#SBATCH --output=logs/round4-V3-maf0/%x_%j.out
#SBATCH --error=logs/round4-V3-maf0/%x_%j.err
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --partition=gpu

# =============================================================================
# Create symlink from timestamped training dir to checkpoints/best
# =============================================================================
# Training saves to a timestamped subdirectory like:
#   pil_trajectory_attention_maf0_actionhist3/training/bc_trajectory_training_YYYYMMDD_HHMMSS/
# This script finds the latest one and creates the expected symlink at:
#   pil_trajectory_attention_maf0_actionhist3/training/checkpoints/best
# =============================================================================

set -e
cd <repo-root>

TRAIN_BASE="experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0_actionhist3/training"

echo "=============================================="
echo "Creating symlink for action history K=3 model"
echo "=============================================="

# Find the latest timestamped training directory
LATEST_DIR=$(ls -dt "${TRAIN_BASE}"/bc_trajectory_training_* 2>/dev/null | head -1)

if [ -z "$LATEST_DIR" ]; then
    echo "ERROR: No training directory found in ${TRAIN_BASE}"
    exit 1
fi

echo "Found training dir: $LATEST_DIR"

# Check that best checkpoint exists
if [ ! -d "${LATEST_DIR}/checkpoints/best" ]; then
    echo "ERROR: No best checkpoint found at ${LATEST_DIR}/checkpoints/best"
    echo "Available checkpoints:"
    ls -la "${LATEST_DIR}/checkpoints/" 2>/dev/null || echo "  (none)"
    exit 1
fi

# Create parent directory and symlink
mkdir -p "${TRAIN_BASE}/checkpoints"
ln -sfn "$(realpath "${LATEST_DIR}/checkpoints/best")" "${TRAIN_BASE}/checkpoints/best"

echo "Symlink created:"
echo "  ${TRAIN_BASE}/checkpoints/best -> $(readlink -f "${TRAIN_BASE}/checkpoints/best")"
echo ""
echo "=============================================="
echo "Symlink complete!"
echo "=============================================="
