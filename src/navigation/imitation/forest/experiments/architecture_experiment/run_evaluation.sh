#!/bin/bash
# Evaluate all trained architecture experiment models
# Run from project root: ./src/navigation/imitation/forest/experiments/architecture_experiment/run_evaluation.sh

set -e

# Activate environment
source activate.sh

echo "========================================"
echo "Architecture Experiment Evaluation"
echo "========================================"

# Paths
TRAINING_DIR="data/navigation/imitation/training/forest_trajectory/a_star/architecture_experiment"
LOCOMOTION_CHECKPOINT="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080"

# Evaluation settings
NUM_EPISODES=300
BATCH_SIZE=100
HORIZON=10
LOOKAHEAD_INDEX=1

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

# Evaluate each model
for RUN_DIR in $TRAINING_RUNS; do
    RUN_NAME=$(basename "$RUN_DIR")
    CHECKPOINT="$RUN_DIR/checkpoints/best"

    if [ ! -d "$CHECKPOINT" ]; then
        echo "Skipping $RUN_NAME: No best checkpoint found"
        continue
    fi

    echo "========================================"
    echo "Evaluating: $RUN_NAME"
    echo "Checkpoint: $CHECKPOINT"
    echo "========================================"

    python src/navigation/imitation/forest/eval_forest_student.py \
        --student-checkpoint "$CHECKPOINT" \
        --locomotion-checkpoint "$LOCOMOTION_CHECKPOINT" \
        --trajectory-mode \
        --horizon $HORIZON \
        --lookahead-index $LOOKAHEAD_INDEX \
        --parallel \
        --batch-size $BATCH_SIZE \
        --num-episodes $NUM_EPISODES

    echo ""
    echo "Completed: $RUN_NAME"
    echo ""
done

echo "========================================"
echo "All evaluations complete!"
echo "========================================"
