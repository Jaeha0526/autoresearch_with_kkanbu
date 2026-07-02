#!/bin/bash
# IQL Hyperparameters Experiment - Evaluation
# Evaluates all trained models on 60x60 room
set -e

# Activate environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../../../.." && pwd)"
cd "$PROJECT_ROOT"
source activate.sh

# Paths
TRAINING_DIR="data/navigation/offline_rl/training/iql"
EVAL_DIR="data/navigation/offline_rl/evaluation/iql_hyperparams"
LOCOMOTION="example_data/locomotion/training/Go1JoystickFlatTerrain_20251013_204628/checkpoints/000100270080"
EVAL_SCRIPT="src/navigation/training/offline_rl/eval_offline_rl.py"

# Evaluation settings (60x60m room for generalization test)
NUM_EPISODES=300
BATCH_SIZE=100
MAX_STEPS=6000
ROOM_XDIM=60.0
ROOM_YDIM=60.0
OBSTACLE_INTENSITY=0.04
MAX_OBSTACLES=600
SEED=2024

# Check if locomotion checkpoint exists
if [ ! -d "$LOCOMOTION" ]; then
    echo "Error: Locomotion checkpoint not found at $LOCOMOTION"
    exit 1
fi

# Check if training directory exists
if [ ! -d "$TRAINING_DIR" ]; then
    echo "Error: Training directory not found at $TRAINING_DIR"
    echo "Please run the training experiments first."
    exit 1
fi

# Create evaluation directory
mkdir -p "$EVAL_DIR"

echo "========================================"
echo "IQL Hyperparameters Experiment - Evaluation"
echo "Training dir: $TRAINING_DIR"
echo "Eval dir: $EVAL_DIR"
echo "Room size: ${ROOM_XDIM}x${ROOM_YDIM}m"
echo "Episodes: $NUM_EPISODES"
echo "========================================"

# Find hyperparams experiment runs (iql_20251220_22* onwards)
for RUN_DIR in "$TRAINING_DIR"/iql_20251220_2* "$TRAINING_DIR"/iql_20251221_*; do
    if [ ! -d "$RUN_DIR" ]; then
        continue
    fi

    RUN_NAME=$(basename "$RUN_DIR")
    CHECKPOINT="$RUN_DIR/checkpoints/best"

    if [ ! -d "$CHECKPOINT" ]; then
        echo "Warning: No best checkpoint found for $RUN_NAME, skipping..."
        continue
    fi

    echo ""
    echo "========================================"
    echo "Evaluating: $RUN_NAME"
    echo "========================================"

    python "$EVAL_SCRIPT" \
        "$CHECKPOINT" \
        --locomotion "$LOCOMOTION" \
        --parallel \
        --batch-size $BATCH_SIZE \
        --num-episodes $NUM_EPISODES \
        --max-steps $MAX_STEPS \
        --room-xdim $ROOM_XDIM \
        --room-ydim $ROOM_YDIM \
        --obstacle-intensity $OBSTACLE_INTENSITY \
        --max-obstacles $MAX_OBSTACLES \
        --seed $SEED \
        --output-dir "$EVAL_DIR/$RUN_NAME"

    echo "Completed: $RUN_NAME"
done

echo ""
echo "========================================"
echo "All evaluations completed!"
echo "Results saved to: $EVAL_DIR"
echo "========================================"
