#!/bin/bash
#SBATCH --job-name=r4v3_pil_traj_maf0_baseline
#SBATCH --output=logs/round4-V3-maf0/%x_%j.out
#SBATCH --error=logs/round4-V3-maf0/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 4 V3 MAF0: PIL Trajectory MLP - Baseline Evaluation
# =============================================================================
# Evaluates on training-distribution defaults:
#   30x30 room, 0.04 density, circle shape, 0.3m radius
#
# Usage:
#   sbatch experiment_for_paper/round4-V3-env/scripts/maf0/4_eval_pil_trajectory_mlp_maf0_baseline.sh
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

echo "=============================================="
echo "Round 4 V3 MAF0: PIL Trajectory MLP - Baseline Evaluation"
echo "Start time: $(date)"
echo "=============================================="

JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/main.py evaluate \
    configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_maf0/eval_baseline.py

echo ""
echo "=============================================="
echo "Evaluation complete!"
echo "End time: $(date)"
echo "=============================================="
