#!/bin/bash
#SBATCH --job-name=r3_pil_traj_obs_sizes
#SBATCH --output=logs/round3/%x_%j.out
#SBATCH --error=logs/round3/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 3: PIL Trajectory - Obstacle Size Generalization
# Tests: 0.1, 0.2, 0.3 (baseline), 0.5, 1.0 meter radius
#
# Fixes applied:
# - vmap signature fix (2-arg when use_lidar_safety=False)
# - invert_lidar=True (old LIDAR convention for pre-Jan16 models)
# - reference_distance=15.0
# - use_lidar_safety=False
# =============================================================================

set -e
cd <repo-root>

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
echo "Round 3: PIL Trajectory - Obstacle Size Generalization"
echo "Start time: $(date)"
echo "=============================================="

python src/navigation/main.py evaluate \
    configs/Go1NavigationForestEnvV2/generalizability/eval_circle_radii.py

echo ""
echo "=============================================="
echo "Evaluation complete!"
echo "End time: $(date)"
echo "=============================================="
