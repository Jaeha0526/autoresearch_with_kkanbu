#!/bin/bash
#SBATCH --job-name=r4v3_maf0_gen_traj
#SBATCH --output=logs/round4-V3-maf0/%x_%j.out
#SBATCH --error=logs/round4-V3-maf0/%x_%j.err
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Round 4 V3 MAF0: Convert Velocity Dataset to Trajectory Format
# =============================================================================
# Converts the MAF0 velocity dataset to trajectory format (horizon=10 waypoints).
#
# Input:  astar_demos_30x30_v3_maf0_with_positions.hdf5 (66D obs, has positions)
# Output: astar_demos_30x30_v3_maf0_trajectories_h10.hdf5
#
# Usage:
#   sbatch experiment_for_paper/round4-V3-env/scripts/maf0/0a_generate_trajectory_data_maf0.sh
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
echo "Round 4 V3 MAF0: Convert to Trajectory Dataset"
echo "=============================================="
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo ""

DATA_DIR="experiment_for_paper/round4-V3-env/data"
SOURCE_HDF5="${DATA_DIR}/astar_demos_30x30_v3_maf0_with_positions.hdf5"
TRAJ_HDF5="${DATA_DIR}/astar_demos_30x30_v3_maf0_trajectories_h10.hdf5"

# Verify source dataset exists and has positions
if [ ! -f "$SOURCE_HDF5" ]; then
    echo "ERROR: Source dataset not found at $SOURCE_HDF5"
    echo "Run 0_collect_data_maf0.sh first."
    exit 1
fi

echo "Source dataset: $SOURCE_HDF5"
echo "Verifying robot_positions exist in source..."
python -c "
import h5py
f = h5py.File('${SOURCE_HDF5}', 'r')
keys = list(f.keys())
print(f'  Keys: {keys}')
assert 'robot_positions' in keys, 'robot_positions not found!'
assert 'robot_headings' in keys, 'robot_headings not found!'
print(f'  robot_positions: {f[\"robot_positions\"].shape}')
print(f'  robot_headings: {f[\"robot_headings\"].shape}')
print(f'  observations: {f[\"observations\"].shape}')
print(f'  episode_starts: {f[\"episode_starts\"].shape}')
f.close()
print('  Verified OK!')
"
echo ""

# Convert to trajectory format
if [ -f "$TRAJ_HDF5" ]; then
    echo "Trajectory dataset already exists: $TRAJ_HDF5"
    echo "Skipping conversion."
else
    echo "Converting to trajectory format (horizon=10, dt=0.5)..."
    echo ""

    python src/navigation/imitation/forest/convert_to_trajectory_dataset_v2.py \
        "$SOURCE_HDF5" \
        "$TRAJ_HDF5" \
        --horizon 10 \
        --dt 0.5

    echo ""
    echo "Conversion complete. Dataset: $TRAJ_HDF5"
fi

echo ""
echo "=============================================="
echo "Data generation complete!"
echo "End time: $(date)"
echo "=============================================="
echo ""
echo "Output: $TRAJ_HDF5"
echo ""
echo "Next: Submit training scripts:"
echo "  sbatch experiment_for_paper/round4-V3-env/scripts/maf0/1_train_pil_control_maf0.sh"
echo "  sbatch experiment_for_paper/round4-V3-env/scripts/maf0/1a_train_pil_trajectory_mlp_maf0.sh"
