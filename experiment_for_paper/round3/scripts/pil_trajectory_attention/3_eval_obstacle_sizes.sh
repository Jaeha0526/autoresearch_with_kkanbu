#!/bin/bash
#SBATCH --job-name=r3_attn_obstsizes
#SBATCH --output=<repo-root>/logs/round3/r3_attn_obstsizes_%j.out
#SBATCH --error=<repo-root>/logs/round3/r3_attn_obstsizes_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

cd <repo-root>

# Environment setup
source activate.sh
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1

# Load CUDA
module load cuda/12.1

# Set library paths
export LD_LIBRARY_PATH=/central/software/cuda/12.1/lib64:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/central<home>/miniforge3/envs/jax_cuda/lib:$LD_LIBRARY_PATH

echo "Starting PIL Trajectory Attention obstacle size generalization evaluation..."
echo "Timestamp: $(date)"

ALGORITHM=pil_trajectory_attention JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/main.py evaluate \
    configs/Go1NavigationForestEnvV2/generalizability/eval_circle_radii.py

echo "Evaluation complete at $(date)"
