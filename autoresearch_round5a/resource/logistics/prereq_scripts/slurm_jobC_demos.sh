#!/bin/bash
#SBATCH --job-name=r5_prereq_jobC_demos
#SBATCH --partition=gpu
#SBATCH --account=<account>
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=autoresearch_round5a/resource/logistics/prereq_scripts/logs/jobC_demos_%j.out
#SBATCH --error=autoresearch_round5a/resource/logistics/prereq_scripts/logs/jobC_demos_%j.err

# Job C — C1 demo collection + horizon-10 trajectory conversion.
# Submit with: sbatch --dependency=afterok:<JOB_B_ID> slurm_jobC_demos.sh

set -e

REPO_ROOT=<repo-root>
cd "$REPO_ROOT"

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
module load python/3.11.6-gcc-13.2.0-fh6i4o3
source venv/bin/activate
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

# JAX / MuJoCo env vars (subset of activate.sh — inlined to avoid the
# show_quickstart_commands tail that activate.sh sources from utils.sh).
VENV_SITE_PACKAGES="venv/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
# GPU partition nodes lack libOSMesa (login node has it; compute nodes don't),
# so the previous run (63971659) crashed on PyOpenGL init with
# `AttributeError: 'NoneType' object has no attribute 'glGetError'` — that
# error is NOT an ImportError, so mujoco/__init__.py's try/except didn't
# catch it. EGL ships with the NVIDIA driver, so it's reliably present on
# gpu nodes. The collector (collect_demos_vmap.py) doesn't actually render
# anything, so any working GL platform satisfies the import-time check.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1

mkdir -p data/imitation/forest

echo "Start: $(date)"
echo "Node: $(hostname)"
nvidia-smi | head -20 || true

# Step 1: collect raw demos.
python src/navigation/imitation/expert_data/collect_demos/collect_demos_vmap.py \
    autoresearch_round5a/resource/logistics/prereq_scripts/collect_demos_v5_clean.yaml

# Step 2: convert to horizon-10 trajectory dataset.
# room-xdim/ydim are required overrides — defaults are 30/60, and the
# y-default misnormalizes V5 positions (per prerequisites.md C1).
python src/navigation/imitation/forest/convert_to_trajectory_dataset_from_positions.py \
    data/imitation/forest/v5_clean.hdf5 \
    data/imitation/forest/v5_clean_trajectory.hdf5 \
    --horizon 10 --room-xdim 30 --room-ydim 30

echo "End: $(date)"
ls -la data/imitation/forest/v5_clean*
