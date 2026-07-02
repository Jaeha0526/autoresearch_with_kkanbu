#!/bin/bash
# Run all horizon experiments
# Run from project root: ./src/navigation/imitation/forest/experiments/horizon_experiment/run_experiments.sh

set -e

# Activate environment
source activate.sh

echo "========================================"
echo "Horizon Experiment"
echo "========================================"

# Dataset paths for each horizon
DATASET_H5="data/navigation/demonstrations/forest/forest_trajectory/a_star/expert_10k_inf1.5m_walls_traj_h5.hdf5"
DATASET_H10="data/navigation/demonstrations/forest/forest_trajectory/a_star/expert_10k_inf1.5m_walls_traj_h10.hdf5"
DATASET_H15="data/navigation/demonstrations/forest/forest_trajectory/a_star/expert_10k_inf1.5m_walls_traj_h15.hdf5"

# Config directory
CONFIG_DIR="src/navigation/imitation/forest/experiments/horizon_experiment/configs"

# Configs and their corresponding datasets
declare -A CONFIG_DATASETS
CONFIG_DATASETS["horizon_h5"]="$DATASET_H5"
CONFIG_DATASETS["horizon_h10"]="$DATASET_H10"
CONFIG_DATASETS["horizon_h15"]="$DATASET_H15"

# Check if specific config requested
if [ $# -eq 1 ]; then
    CONFIGS=("$1")
    echo "Running single config: $1"
else
    CONFIGS=("horizon_h5" "horizon_h10" "horizon_h15")
fi

echo "Running ${#CONFIGS[@]} experiments..."
echo ""

for CONFIG in "${CONFIGS[@]}"; do
    CONFIG_FILE="$CONFIG_DIR/${CONFIG}.yaml"
    DATASET="${CONFIG_DATASETS[$CONFIG]}"

    if [ ! -f "$CONFIG_FILE" ]; then
        echo "Config file not found: $CONFIG_FILE"
        continue
    fi

    if [ ! -f "$DATASET" ]; then
        echo "Dataset not found for $CONFIG: $DATASET"
        echo "Please run generate_datasets.sh first."
        continue
    fi

    echo "========================================"
    echo "Running: $CONFIG"
    echo "Config: $CONFIG_FILE"
    echo "Dataset: $DATASET"
    echo "========================================"

    python src/navigation/imitation/forest/train_trajectory_student.py \
        "$DATASET" \
        --config "$CONFIG_FILE"

    echo ""
    echo "Completed: $CONFIG"
    echo ""
done

echo "========================================"
echo "All horizon experiments complete!"
echo "========================================"
