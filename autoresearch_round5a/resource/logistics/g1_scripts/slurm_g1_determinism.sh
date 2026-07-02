#!/bin/bash
#SBATCH --job-name=r5_prereq_g1_determinism
#SBATCH --partition=gpu
#SBATCH --account=<account>
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:p100:1
# Switched H200→P100 because the H200 queue had a 7-hour wait; P100 has
# 16 idle nodes (64 GPUs) available immediately. The eval config was
# further reduced in scope to keep each P100 run inside the 4h limit.
#SBATCH --array=1-5
#SBATCH --output=autoresearch_round5a/resource/logistics/g1_scripts/logs/g1_determinism_%A_%a.out
#SBATCH --error=autoresearch_round5a/resource/logistics/g1_scripts/logs/g1_determinism_%A_%a.err

# G1 — Eval determinism check (prerequisites.md G1).
#
# 5-task SLURM array: each task runs ONE identical six-density sweep on
# its own H200 GPU. Same checkpoint, same seed (2024), same config across
# all 5 tasks — what differs is the per-task GPU (different physical
# device, same model). The summarizer (separate dependent job)
# aggregates composite-score spread.
#
# Why H200 + array (not P100 sequential):
#   - First attempt 63973557 was on P100 sequential: the eval is bound
#     by Python-side per-step ops (jp.where / list.append force
#     host↔device sync), and the rate was ~0.5 steps/sec → 100h per
#     run. Untenable.
#   - H200 has much lower per-op latency, so even though the eval is
#     not GPU-bound it runs much faster (~5–10× empirically common).
#   - Parallel array means total wall time ≈ one run, not five.
#
# Cross-device determinism is itself an interesting finding for G1 —
# if 5 H200 GPUs (same model) drift > 0.3 pp, that's worth knowing.
#
# Pass: max − min composite < 0.3 pp → G1 done.
# Fail: ≥ 0.3 pp → tune XLA flags (--xla_gpu_deterministic_ops=true),
# RNG key pinning, MJX state init; resubmit.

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

RUN_NAME="g1_pure_rl_run_${SLURM_ARRAY_TASK_ID}"

echo "Start: $(date)"
echo "Node:  $(hostname)"
echo "Array: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "RUN:   ${RUN_NAME}"
nvidia-smi | head -20 || true

echo
echo "================================================================"
echo "G1 ${RUN_NAME} start: $(date)"
echo "================================================================"
G1_RUN_NAME="${RUN_NAME}" python src/navigation/main.py evaluate \
    src/navigation/configs/Go1NavigationForestEnvV5/g1_pure_rl/evaluation_config.py
echo
echo "G1 ${RUN_NAME} done: $(date)"
