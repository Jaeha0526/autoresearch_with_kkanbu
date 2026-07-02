#!/bin/bash
# PIL Control - Learning Rate Experiment Runner (V3)
# =============================================
# Runs all LR experiments for velocity prediction (PIL Control) on V3 data.
#
# Usage:
#   ./run_experiments.sh                    # Run all experiments
#   ./run_experiments.sh lr_5e3_cosine_w3k  # Run specific config
#
# Results will be saved to:
#   experiment_for_paper/round4-V3-env/pil_control/lr_experiment/

set -e  # Exit on error

# Configuration
DATASET="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3.hdf5"
CONFIG_DIR="src/navigation/imitation/forest/experiments/pil_control/lr_experiment/configs"
TRAIN_SCRIPT="src/navigation/imitation/forest/train_forest_student.py"

# All configs to run
ALL_CONFIGS=(
    "lr_1e3_constant"
    "lr_1e3_cosine_w1k"
    "lr_3e3_constant"
    "lr_3e3_cosine_w2k"
    "lr_5e3_cosine_w3k"
    "lr_5e3_cosine_w5k"
    "lr_1e2_cosine_w1k"
    "lr_3e3_plateau_p10_f07"
)

# Check dataset exists
if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    echo "Please ensure the dataset exists or run data generation first."
    exit 1
fi

echo "========================================"
echo "PIL Control - Learning Rate Experiment (V3)"
echo "========================================"
echo "Dataset: $DATASET"
echo "Configs: ${#ALL_CONFIGS[@]} total"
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
    echo "Start time: $(date)"
    echo "========================================"

    python "$TRAIN_SCRIPT" "$DATASET" --config "$config_path"

    echo ""
    echo "Completed: $config_name"
    echo "End time: $(date)"
    echo ""
}

# Main execution
if [ $# -eq 1 ]; then
    # Run specific config
    run_experiment "$1"
else
    # Run all configs
    total=${#ALL_CONFIGS[@]}
    current=1

    for config in "${ALL_CONFIGS[@]}"; do
        echo "Step $current/$total: Running $config..."
        echo ""
        run_experiment "$config"
        current=$((current + 1))
    done

    echo "========================================"
    echo "All $total experiments completed!"
    echo "========================================"
    echo ""
    echo "Next steps:"
    echo "  1. Run evaluation: ./run_evaluation.sh"
    echo "  2. Analyze results and select best LR config"
    echo ""
fi
