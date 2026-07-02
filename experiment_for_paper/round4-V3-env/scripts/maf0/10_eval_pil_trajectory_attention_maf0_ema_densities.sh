#!/bin/bash
#SBATCH --job-name=r4v3_maf0_ema_attn_densities
#SBATCH --output=logs/round4-V3-maf0/%x_%j.out
#SBATCH --error=logs/round4-V3-maf0/%x_%j.err
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 4 V3 MAF0 + EMA: PIL Trajectory Attention - density evaluation
# =============================================================================
# Same checkpoint as pil_trajectory_attention_maf0, but with EMA command
# smoothing (alpha=0.15) on vyaw to reduce oscillatory indecision.
#
# Output: experiment_for_paper/round4-V3-env/generalizability/pil_trajectory_attention_maf0_ema/density/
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

mkdir -p logs/round4-V3-maf0

echo "=============================================="
echo "Round 4 V3 MAF0 + EMA: PIL Trajectory Attention - densities"
echo "EMA smoothing: alpha=0.15, smooth_vyaw=True"
echo "Start time: $(date)"
echo "=============================================="

JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/main.py evaluate \
    configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_attention_maf0_ema/eval_densities.py

echo ""
echo "=============================================="
echo "Evaluation complete!"
echo "End time: $(date)"
echo "=============================================="
