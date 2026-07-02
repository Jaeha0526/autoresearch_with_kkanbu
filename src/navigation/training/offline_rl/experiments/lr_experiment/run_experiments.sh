#!/bin/bash
# IQL Learning Rate Experiment
# Tests different learning rates and schedules
set -e

# Activate environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../../../.." && pwd)"
cd "$PROJECT_ROOT"
source activate.sh

# Paths
DATASET="experiment_for_paper/round3/data/astar_demos_30x30_v2_trajectories_iql.hdf5"
CONFIG_DIR="src/navigation/training/offline_rl/experiments/lr_experiment/configs"
TRAIN_SCRIPT="src/navigation/training/offline_rl/train_offline_rl.py"

# All configurations
CONFIGS=(
    "lr_1e4_constant"
    "lr_3e4_constant"
    "lr_3e4_cosine_w1k"
    "lr_3e4_cosine_w5k"
    "lr_1e3_constant"
    "lr_1e3_cosine_w1k"
    "lr_3e3_cosine_w2k"
    "lr_3e3_cosine_w5k"
)

# Check if dataset exists
if [ ! -f "$DATASET" ]; then
    echo "Error: Dataset not found at $DATASET"
    echo "Please run the dataset preparation script first."
    exit 1
fi

# Allow running single config or all
if [ $# -eq 1 ]; then
    CONFIGS=("$1")
    echo "Running single config: $1"
fi

echo "========================================"
echo "IQL Learning Rate Experiment"
echo "Dataset: $DATASET"
echo "Configs: ${#CONFIGS[@]}"
echo "========================================"

for CONFIG in "${CONFIGS[@]}"; do
    echo ""
    echo "========================================"
    echo "Running: $CONFIG"
    echo "========================================"

    CONFIG_PATH="$CONFIG_DIR/${CONFIG}.yaml"
    if [ ! -f "$CONFIG_PATH" ]; then
        echo "Warning: Config not found: $CONFIG_PATH, skipping..."
        continue
    fi

    python "$TRAIN_SCRIPT" "$DATASET" --config "$CONFIG_PATH"

    echo "Completed: $CONFIG"
done

echo ""
echo "========================================"
echo "All experiments completed!"
echo "========================================"
