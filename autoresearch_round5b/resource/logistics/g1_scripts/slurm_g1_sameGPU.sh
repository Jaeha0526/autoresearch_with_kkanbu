#!/bin/bash
#SBATCH --job-name=r5_prereq_g1_sameGPU
#SBATCH --partition=gpu
#SBATCH --account=<account>
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:p100:1
#SBATCH --output=autoresearch_round5b/resource/logistics/g1_scripts/logs/g1_sameGPU_%j.out
#SBATCH --error=autoresearch_round5b/resource/logistics/g1_scripts/logs/g1_sameGPU_%j.err

# G1 — Eval determinism check, attempt 2 (same-GPU, sequential).
#
# Attempt 1 (SLURM array 63973743) spread 10.56 pp across 5 P100 nodes.
# Step 1 of the diagnosis from G1_REPORT.md is to isolate cross-device
# floating-point divergence from in-eval non-determinism by running all
# 5 sweeps on the SAME physical GPU sequentially.
#
# Same checkpoint, same seed, same reduced scope (10 ep/density,
# episode_length=1000) — the only difference vs attempt 1 is that all 5
# runs share one GPU instead of spreading across 3 nodes.
#
# Outputs: experiment_for_paper/round5-V5-env/generalizability/g1_sameGPU_run_{1..5}/
# Summary: summarize_g1.py at end.

set -e

REPO_ROOT=<repo-root>
cd "$REPO_ROOT"

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
module load python/3.11.6-gcc-13.2.0-fh6i4o3
source venv/bin/activate
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

VENV_SITE_PACKAGES="venv/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1

echo "Start: $(date)"
echo "Node:  $(hostname)"
nvidia-smi | head -20 || true

N_RUNS=5
RESULTS_BASE="experiment_for_paper/round5-V5-env/generalizability"
RUN_PREFIX="g1_sameGPU_run_"

for i in $(seq 1 $N_RUNS); do
    RUN_NAME="${RUN_PREFIX}${i}"
    echo
    echo "================================================================"
    echo "G1 ${RUN_NAME} start: $(date)"
    echo "================================================================"
    G1_RUN_NAME="${RUN_NAME}" python src/navigation/main.py evaluate \
        src/navigation/configs/Go1NavigationForestEnvV5/g1_pure_rl/evaluation_config.py
    echo "G1 ${RUN_NAME} done: $(date)"
done

echo
echo "================================================================"
echo "Composite-score spread across $N_RUNS same-GPU runs"
echo "================================================================"
python autoresearch_round5b/resource/logistics/g1_scripts/summarize_g1.py \
    --results-base "$RESULTS_BASE" \
    --runs "$N_RUNS" \
    --run-name-prefix "$RUN_PREFIX"

echo
echo "End: $(date)"
