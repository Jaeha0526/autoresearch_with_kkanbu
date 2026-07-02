#!/bin/bash
#SBATCH --job-name=r4v3_maf0_collect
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
# Round 4 V3 MAF0: Collect Expert Demonstrations (min_alignment_factor=0.0)
# =============================================================================
# Collects expert demonstrations using A* + Pure Pursuit with
# min_alignment_factor=0.0 (allows in-place rotation when heading error > 90).
#
# Config: astar_demos_30x30_v3_maf0_with_positions.config.yaml
# Output: astar_demos_30x30_v3_maf0_with_positions.hdf5
#
# Usage:
#   sbatch experiment_for_paper/round4-V3-env/scripts/maf0/0_collect_data_maf0.sh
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
echo "Round 4 V3 MAF0: Collect Expert Demonstrations"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo ""

CONFIG="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_with_positions.config.yaml"
OUTPUT="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_with_positions.hdf5"

echo "Config: $CONFIG"
echo "Output: $OUTPUT"
echo "Key change: min_alignment_factor=0.0 (allows in-place rotation)"
echo ""

if [ -f "$OUTPUT" ]; then
    echo "Output file already exists: $OUTPUT"
    echo "Skipping data collection."
else
    python src/navigation/imitation/expert_data/collect_demos/collect_demos_vmap.py \
        "$CONFIG"

    echo ""
    echo "Data collection complete."
fi

echo ""
echo "=============================================="
echo "Data collection complete!"
echo "End time: $(date)"
echo "=============================================="
echo ""
echo "Output: $OUTPUT"
echo ""
echo "Next: Convert to trajectory format:"
echo "  sbatch experiment_for_paper/round4-V3-env/scripts/maf0/0a_generate_trajectory_data_maf0.sh"
