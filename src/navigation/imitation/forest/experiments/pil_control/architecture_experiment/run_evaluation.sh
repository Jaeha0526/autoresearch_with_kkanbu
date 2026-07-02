#!/bin/bash
# PIL Control - Evaluate all trained Architecture experiment models (V3)
# Uses a dedicated eval config with simplified generalizability tests:
#   - Room sizes: 10x10, 30x30 (baseline), 50x50
#   - Densities: 0.04 (baseline), 0.08, 0.16
#
# Run from project root:
#   ./src/navigation/imitation/forest/experiments/pil_control/architecture_experiment/run_evaluation.sh

set -e

echo "========================================"
echo "PIL Control - Architecture Experiment Evaluation (V3)"
echo "========================================"

# Paths
TRAINING_DIR="data/navigation/imitation/evaluation/forest/pil_control/architecture_experiment"
EVAL_DIR="data/navigation/imitation/evaluation/forest/pil_control/architecture_experiment/eval"
EVAL_CONFIG="src/navigation/configs/Go1NavigationForestEnvV3/generalizability/eval_pil_control_experiment.py"
PYC_PATTERN="src/navigation/configs/Go1NavigationForestEnvV3/generalizability/__pycache__/eval_pil_control_experiment.cpython-*.pyc"
STAGING_DIR="data/navigation/imitation/evaluation/forest/pil_control/_eval_staging"

# Skip list - add timestamps of already evaluated models here
SKIP_LIST=(
    # Add completed evaluations here, e.g.:
    # "bc_training_20260201_123456"
)

# Create eval directory
mkdir -p "$EVAL_DIR"

# Find all training runs and evaluate
echo "Looking for trained models in: $TRAINING_DIR"
echo ""

# Get list of training directories (sorted by name)
TRAINING_RUNS=$(find "$TRAINING_DIR" -maxdepth 1 -type d -name "bc_training_*" 2>/dev/null | sort)

if [ -z "$TRAINING_RUNS" ]; then
    echo "No training runs found in $TRAINING_DIR"
    echo "Please run training first: ./run_experiments.sh"
    exit 1
fi

echo "Found training runs:"
echo "$TRAINING_RUNS"
echo ""

# Ensure we restore the config on exit (even on error)
cleanup() {
    echo ""
    echo "Restoring PLACEHOLDER_CHECKPOINT in eval config..."
    sed -i "s|navigation_checkpoint = \".*\"|navigation_checkpoint = \"PLACEHOLDER_CHECKPOINT\"|" "$EVAL_CONFIG"
    rm -f $PYC_PATTERN
    rm -rf "$STAGING_DIR"
    echo "Restored."
}
trap cleanup EXIT

# Evaluate each model
for RUN_DIR in $TRAINING_RUNS; do
    RUN_NAME=$(basename "$RUN_DIR")
    CHECKPOINT="$RUN_DIR/checkpoints/best"

    # Check if this run should be skipped
    SKIP=false
    for SKIP_NAME in "${SKIP_LIST[@]}"; do
        if [ "$RUN_NAME" == "$SKIP_NAME" ]; then
            SKIP=true
            break
        fi
    done

    if [ "$SKIP" = true ]; then
        echo "Skipping $RUN_NAME: Already evaluated"
        continue
    fi

    if [ ! -d "$CHECKPOINT" ]; then
        echo "Skipping $RUN_NAME: No best checkpoint found"
        continue
    fi

    # Check if already evaluated
    OUTPUT_DIR="$EVAL_DIR/$RUN_NAME"
    if [ -f "$OUTPUT_DIR/metrics.json" ]; then
        echo "Skipping $RUN_NAME: Already has metrics.json"
        continue
    fi

    echo "========================================"
    echo "Evaluating: $RUN_NAME"
    echo "Checkpoint: $CHECKPOINT"
    echo "Output: $OUTPUT_DIR"
    echo "Start time: $(date)"
    echo "========================================"

    # Set checkpoint in dedicated eval config
    sed -i "s|navigation_checkpoint = \".*\"|navigation_checkpoint = \"$CHECKPOINT\"|" "$EVAL_CONFIG"
    rm -f $PYC_PATTERN  # Force Python to recompile (fixes .pyc caching bug)

    # Run evaluation
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/eval_pil_control_experiment.py

    # Copy results from staging dir to per-model output dir
    mkdir -p "$OUTPUT_DIR"
    if [ -d "$STAGING_DIR" ]; then
        cp -r "$STAGING_DIR"/* "$OUTPUT_DIR/" 2>/dev/null || true
        rm -rf "$STAGING_DIR"
    fi

    # Restore placeholder for next iteration
    sed -i "s|navigation_checkpoint = \".*\"|navigation_checkpoint = \"PLACEHOLDER_CHECKPOINT\"|" "$EVAL_CONFIG"
    rm -f $PYC_PATTERN

    echo ""
    echo "Completed: $RUN_NAME"
    echo "End time: $(date)"
    echo ""
done

echo "========================================"
echo "All evaluations complete!"
echo "========================================"
echo ""
echo "Results saved to: $EVAL_DIR"
echo ""
