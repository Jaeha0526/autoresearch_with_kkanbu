#!/bin/bash
# Run all architecture experiments
# Run from project root: ./src/navigation/imitation/forest/experiments/architecture_experiment/run_experiments.sh

set -e

# Activate environment
source activate.sh

echo "========================================"
echo "Architecture Experiment"
echo "========================================"

# Dataset
DATASET="data/navigation/demonstrations/forest/forest_trajectory/a_star/expert_1600ep_inf1.5m_success_traj.hdf5"

# Config directory
CONFIG_DIR="src/navigation/imitation/forest/experiments/architecture_experiment/configs"

# Configs to run (in order)
CONFIGS=(
    "arch_baseline"
    "arch_wider"
    "arch_deeper"
)

echo "Dataset: $DATASET"
echo "Configs: ${#CONFIGS[@]} configurations"
echo ""

# Check if specific config requested
if [ $# -eq 1 ]; then
    CONFIGS=("$1")
    echo "Running single config: $1"
fi

echo "Running all ${#CONFIGS[@]} experiments..."
echo ""

for CONFIG in "${CONFIGS[@]}"; do
    CONFIG_FILE="$CONFIG_DIR/${CONFIG}.yaml"

    if [ ! -f "$CONFIG_FILE" ]; then
        echo "Config file not found: $CONFIG_FILE"
        continue
    fi

    echo "========================================"
    echo "Running: $CONFIG"
    echo "Config: $CONFIG_FILE"
    echo "========================================"

    python src/navigation/imitation/forest/train_trajectory_student.py \
        "$DATASET" \
        --config "$CONFIG_FILE"

    echo ""
    echo "Completed: $CONFIG"
    echo ""
done

echo "========================================"
echo "All architecture experiments complete!"
echo "========================================"
