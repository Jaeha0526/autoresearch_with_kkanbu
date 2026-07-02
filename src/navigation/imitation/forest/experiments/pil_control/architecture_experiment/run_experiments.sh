#!/bin/bash
# PIL Control - Architecture Experiment Runner (V3)
# =============================================
# Runs all architecture experiments for velocity prediction (PIL Control) on V3 data.
#
# IMPORTANT: Run LR experiment first and update the PLACEHOLDER values in configs!
#
# Usage:
#   ./run_experiments.sh                # Run all experiments
#   ./run_experiments.sh arch_baseline  # Run specific config
#
# Results will be saved to:
#   data/navigation/imitation/evaluation/forest/pil_control/architecture_experiment/

set -e  # Exit on error

# Configuration
DATASET="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3.hdf5"
CONFIG_DIR="src/navigation/imitation/forest/experiments/pil_control/architecture_experiment/configs"
TRAIN_SCRIPT="src/navigation/imitation/forest/train_forest_student.py"

# All configs to run
ALL_CONFIGS=(
    "arch_smaller"
    "arch_baseline"
    "arch_wider"
    "arch_deeper"
)

# Check dataset exists
if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    echo "Please ensure the dataset exists or run data generation first."
    exit 1
fi

# Warning about placeholders
echo "========================================"
echo "PIL Control - Architecture Experiment (V3)"
echo "========================================"
echo ""
echo "WARNING: Make sure you have updated the PLACEHOLDER values in configs!"
echo "         (learning_rate, lr_schedule, warmup_steps)"
echo "         Based on LR experiment results."
echo ""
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
    echo "  2. Compare architectures and select best"
    echo ""
fi
