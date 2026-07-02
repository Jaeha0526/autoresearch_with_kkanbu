#!/bin/bash
#SBATCH --job-name=test_jerry_config
#SBATCH --output=logs/round3/%x_%j.out
#SBATCH --error=logs/round3/%x_%j.err
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Test: Using Jerry's EXACT configuration
# =============================================================================

set -e
cd <repo-root>

# Use Jerry's exact setup
source activate.sh
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e

mkdir -p logs/round3

echo "=============================================="
echo "Test: Using Jerry's exact configuration"
echo "MUJOCO_GL=$MUJOCO_GL"
echo "JAX_SKIP_CUDA_CONSTRAINTS_CHECK=$JAX_SKIP_CUDA_CONSTRAINTS_CHECK"
echo "=============================================="
echo "Start time: $(date)"
echo ""

# Run Jerry's exact command
python src/navigation/main.py evaluate \
    configs/Go1NavigationForestEnvV2/generalizability/eval_room_sizes.py

echo ""
echo "=============================================="
echo "Test complete!"
echo "End time: $(date)"
echo "=============================================="
