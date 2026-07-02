#!/bin/bash
#SBATCH --job-name=pil_traj_attn_eval_density
#SBATCH --output=logs/round3/%x_%j.out
#SBATCH --error=logs/round3/%x_%j.err
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# PIL Trajectory LIDAR Attention - Obstacle Density Generalizability Test (V2)
# =============================================================================
# Tests: 0.01, 0.02, 0.04 (baseline), 0.08, 0.16 trees/m²
# Model: PIL Trajectory Attention trained on 30x30 room with 0.04 density
# Results: experiment_for_paper/round3/generalizability/pil_trajectory_attention/density/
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

mkdir -p logs/round3

CONFIG_PATH="configs/Go1NavigationForestEnvV2/generalizability/eval_densities.py"
export ALGORITHM=pil_trajectory_attention

echo "=============================================="
echo "PIL Trajectory Attention - Density Generalizability Test (V2)"
echo "=============================================="
echo "Start time: $(date)"
echo "Config: $CONFIG_PATH"
echo ""
echo "Testing densities: 0.01, 0.02, 0.04, 0.08, 0.16"
echo "Baseline: 0.04 trees/m²"
echo ""

python src/navigation/main.py evaluate "$CONFIG_PATH"

echo ""
echo "=============================================="
echo "Evaluation complete!"
echo "End time: $(date)"
echo "=============================================="
