#!/bin/bash
#SBATCH --job-name=test_lidar_invert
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
# Test: Verify LIDAR inversion fix (invert_lidar=True)
#
# Issue: LIDAR convention changed in commit 6951ca50 (Jan 16, 2026):
#   - OLD: 1.0 - (dist/max_range) → 1=close, 0=far
#   - NEW: dist/max_range → 0=close, 1=far
#
# Models trained before this commit need invert_lidar=True
# Expected: ~89% success on 30x30 room (matching Jerry's results)
# =============================================================================

set -e
cd <repo-root>

# Setup environment
source venv/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="<repo-root>/src:$PYTHONPATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e

mkdir -p logs/round3

echo "=============================================="
echo "Test: LIDAR inversion fix verification"
echo "Testing on 30x30 room with V2 environment"
echo "invert_lidar=True in lidar_config"
echo "=============================================="
echo "Start time: $(date)"
echo ""

# Run evaluation with the fixed code (invert_lidar=True is now in the config)
python src/navigation/main.py evaluate \
    configs/Go1NavigationForestEnvV2/generalizability/eval_room_sizes.py

echo ""
echo "=============================================="
echo "Test complete!"
echo "End time: $(date)"
echo "=============================================="
