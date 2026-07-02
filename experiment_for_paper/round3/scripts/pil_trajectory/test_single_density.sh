#!/bin/bash
#SBATCH --job-name=test_single_density
#SBATCH --output=logs/round3/%x_%j.out
#SBATCH --error=logs/round3/%x_%j.err
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# =============================================================================
# Test: Single density evaluation (0.04 baseline) to compare with room_size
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

echo "=============================================="
echo "Test: Single density evaluation (0.04)"
echo "=============================================="
echo "Start time: $(date)"
echo ""

# Create a temporary Python script to run single density eval
python3 << 'EOF'
import sys
sys.path.insert(0, 'src')

from navigation.main import evaluate
from ml_collections import config_dict
import importlib.util

# Load the config
spec = importlib.util.spec_from_file_location("config", "src/navigation/configs/Go1NavigationForestEnvV2/generalizability/eval_densities.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

# Override to only test 0.04 (baseline)
config.EVAL_CONFIG.intensities = [0.04]
config.EVAL_CONFIG.results_dir = "experiment_for_paper/round3/generalizability/pil_trajectory/density_test"

print("Testing with intensity=0.04 (baseline)")
print(f"reference_distance: {config.ENV_CONFIG.reference_distance}")
print(f"ENV_CONFIG.normalization_config.reference_distance: {config.ENV_CONFIG.normalization_config.reference_distance}")
print(f"room_xdim: {config.ENV_CONFIG.room_config.room_xdim}")
print(f"room_ydim: {config.ENV_CONFIG.room_config.room_ydim}")

# Run evaluation
from navigation.evaluation.evaluator import Evaluator

class ConfigWrapper:
    def __init__(self, env_config, eval_config, env_name):
        self.ENV_CONFIG = env_config
        self.EVAL_CONFIG = eval_config
        self.ENV_NAME = env_name

# Set intensity
config.EVAL_CONFIG.intensity = 0.04
config.EVAL_CONFIG.results_dir = "experiment_for_paper/round3/generalizability/pil_trajectory/density_test/intensity_0_04"

wrapper = ConfigWrapper(config.ENV_CONFIG, config.EVAL_CONFIG, config.ENV_NAME)
evaluator = Evaluator(config=wrapper)
evaluator.evaluate()
EOF

echo ""
echo "=============================================="
echo "Test complete!"
echo "End time: $(date)"
echo "=============================================="
