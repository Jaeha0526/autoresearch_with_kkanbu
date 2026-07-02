#!/bin/bash
#SBATCH --job-name=exp_B{N}-C{S}_data_gen
#SBATCH --output={outputs_root}/{stream}/B{N}/logs/%x_%j.out
#SBATCH --error={outputs_root}/{stream}/B{N}/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_h200:1   # DEFAULT (fast tier). CHOOSE the type live per resource/logistics/gpu_selection.md: never v100; p100 OK but then small+parallel (job array). Bare gpu:1 is REJECTED.
#SBATCH --partition=gpu

# =============================================================================
# TEMPLATE — Expert demonstration data generation
# =============================================================================
#
#   \u26a0\ufe0f  DO NOT REGENERATE DATA BY DEFAULT.
#
# Every existing demonstration dataset lives under
#   {project_root}/experiment_for_paper/round*/data/
# and already covers: V2, V3, MAF=0.3, MAF0, action-history variants, trajectory
# horizon=10, etc. Reuse them via absolute paths from the train script.
#
# Regenerate ONLY when the experiment's card explicitly requires a dataset that
# does not yet exist (e.g. a new observation variant, a new expert
# configuration, a new training density). In that case, write the new dataset
# to the experiment's outputs directory, not back into experiment_for_paper/:
#
#   OUTPUT={outputs_root}/{stream}/B{N}/data/<name>.hdf5
#
# =============================================================================

set -e

WORKTREE={project_root}/autoresearch_round5a/worktrees/{stream}/B{N}-E1
OUTPUT_DIR={outputs_root}/{stream}/B{N}
SCENARIOS={project_root}/experiment_for_paper/data/scenarios_30x30.pkl
OUTPUT_DATA=$OUTPUT_DIR/data/astar_demos_custom.hdf5

cd "$WORKTREE"
mkdir -p "$OUTPUT_DIR"/{data,logs}

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
source {venv}/bin/activate

VENV_SITE_PACKAGES="{venv}/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

echo "Start data gen: $(date)"

# Example: collect 10k trajectory demonstrations at a new density or expert mode.
# Adapt flags per the card (env_version, controller.max_speed, MAF, density, etc.).
python src/navigation/imitation/expert_data/collect_demos/collect_demos_vmap.py \
    --env-version v3 \
    --num-episodes 10000 \
    --batch-size 50 \
    --scenario-path "$SCENARIOS" \
    --output "$OUTPUT_DATA" \
    --success-only \
    --save-robot-positions

# If a trajectory dataset is needed, convert afterwards:
# python src/navigation/imitation/forest/convert_to_trajectory_dataset_v2.py \
#     "$OUTPUT_DATA" "${OUTPUT_DATA%.hdf5}_trajectories_h10.hdf5" \
#     --horizon 10 --dt 0.5

echo "End data gen: $(date)  Output: $OUTPUT_DATA"
