#!/bin/bash
# Learning Rate Experiment Runner
# ===============================
# Runs remaining LR experiments:
# 1. Run lr_1e3_plateau_p5_f05 (reduce_on_plateau with warmup 5k)
# 2. Run lr_3e3_plateau_p3_f05 (reduce_on_plateau with warmup 5k)
#
# Usage:
#   ./run_experiments.sh              # Run all remaining experiments
#   ./run_experiments.sh lr_1e3_plateau_p5_f05  # Run specific config
#
# Results will be saved to:
#   data/navigation/imitation/training/forest_trajectory/a_star/lr_experiment/

set -e  # Exit on error

# Configuration
DATASET="data/navigation/demonstrations/forest/forest_trajectory/a_star/expert_1600ep_inf1.5m_success_traj.hdf5"
CONFIG_DIR="src/navigation/imitation/forest/experiments/lr_experiment/configs"
TRAIN_SCRIPT="src/navigation/imitation/forest/train_trajectory_student.py"

# Remaining configs to run fresh
FRESH_CONFIGS=(
    "lr_1e3_plateau_p5_f05"
    "lr_3e3_plateau_p3_f05"
)

# Check dataset exists
if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    echo "Please ensure the 1,600-episode dataset exists."
    exit 1
fi

echo "========================================"
echo "Learning Rate Experiment - Plateau Runs"
echo "========================================"
echo "Dataset: $DATASET"
echo ""

# Function to run a single experiment
run_experiment() {
    local config_name=$1
    local config_path="${CONFIG_DIR}/${config_name}.yaml"

    if [ ! -f "$config_path" ]; then
        echo "ERROR: Config not found: $config_path"
        return 1
    fi

    echo "========================================"
    echo "Running: $config_name"
    echo "Config: $config_path"
    echo "========================================"

    python "$TRAIN_SCRIPT" "$DATASET" --config "$config_path"

    echo ""
    echo "Completed: $config_name"
    echo ""
}

# Main execution
if [ $# -eq 1 ]; then
    # Run specific config
    run_experiment "$1"
else
    echo "Step 1/2: Running lr_1e3_plateau_p5_f05..."
    echo ""
    run_experiment "lr_1e3_plateau_p5_f05"

    echo "Step 2/2: Running lr_3e3_plateau_p3_f05..."
    echo ""
    run_experiment "lr_3e3_plateau_p3_f05"

    echo "========================================"
    echo "All experiments completed!"
    echo "========================================"
    echo ""
    echo "Next steps:"
    echo "  1. Run evaluation on each checkpoint"
    echo "  2. Generate comparison plots"
    echo ""
fi
