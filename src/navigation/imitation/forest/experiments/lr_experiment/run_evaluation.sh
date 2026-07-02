#!/bin/bash
# Evaluate all trained LR experiment models
# Run from project root: ./src/navigation/imitation/forest/experiments/lr_experiment/run_evaluation.sh

set -e

# Activate environment
source activate.sh

echo "========================================"
echo "LR Experiment Evaluation"
echo "========================================"

# Paths
TRAINING_DIR="data/navigation/imitation/training/forest_trajectory/a_star/lr_experiment"
EVAL_DIR="data/navigation/imitation/evaluation/forest_trajectory/a_star/lr_experiment"
LOCOMOTION_CHECKPOINT="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080"

# Evaluation settings
NUM_EPISODES=300
BATCH_SIZE=100
HORIZON=10
LOOKAHEAD_INDEX=1

# Skip list - add timestamps of already evaluated models here
SKIP_LIST=(
    "bc_trajectory_training_20251125_000941"  # lr=0.01 constant - evaluated
    "bc_trajectory_training_20251125_002116"  # lr=0.01 cosine w/1k warmup - evaluated
    "bc_trajectory_training_20251125_003229"  # lr=0.003 constant - evaluated
    "bc_trajectory_training_20251125_004501"  # lr=0.003 cosine w/2k warmup - evaluated
    "bc_trajectory_training_20251125_213926"  # lr=0.001 cosine w/1k warmup - evaluated
    "bc_trajectory_training_20251125_221014"  # lr=0.001 cosine w/5k warmup - evaluated
    "bc_trajectory_training_20251126_003050"  # lr=0.001 reduce_on_plateau - evaluated
    "bc_trajectory_training_20251126_010427"  # lr=0.003 reduce_on_plateau - evaluated
)

# Find all training runs and evaluate
echo "Looking for trained models in: $TRAINING_DIR"
echo ""

# Get list of training directories (sorted by name)
TRAINING_RUNS=$(find "$TRAINING_DIR" -maxdepth 1 -type d -name "bc_trajectory_training_*" | sort)

if [ -z "$TRAINING_RUNS" ]; then
    echo "No training runs found in $TRAINING_DIR"
    exit 1
fi

echo "Found training runs:"
echo "$TRAINING_RUNS"
echo ""
echo "Skip list: ${SKIP_LIST[*]}"
echo ""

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

    # Create output directory for this model's evaluation
    OUTPUT_DIR="$EVAL_DIR/$RUN_NAME"

    echo "========================================"
    echo "Evaluating: $RUN_NAME"
    echo "Checkpoint: $CHECKPOINT"
    echo "Output: $OUTPUT_DIR"
    echo "========================================"

    python src/navigation/imitation/forest/eval_forest_student.py \
        --student-checkpoint "$CHECKPOINT" \
        --locomotion-checkpoint "$LOCOMOTION_CHECKPOINT" \
        --trajectory-mode \
        --horizon $HORIZON \
        --lookahead-index $LOOKAHEAD_INDEX \
        --parallel \
        --batch-size $BATCH_SIZE \
        --num-episodes $NUM_EPISODES \
        --output-dir "$OUTPUT_DIR"

    echo ""
    echo "Completed: $RUN_NAME"
    echo ""
done

echo "========================================"
echo "All evaluations complete!"
echo "========================================"
