#!/bin/bash
# =============================================================================
# TEMPLATE — Submit the experiment's job chain (data -> train -> eval)
# =============================================================================
# Run this from the worktree. It fires sbatch with --dependency=afterok so
# train waits for data (if present), and eval waits for train.
#
# Usage:
#   cd {project_root}/autoresearch_round5a/worktrees/{stream}/B{N}-E1
#   bash scripts/submit.sh
# =============================================================================

set -e

SCRIPTS_DIR=scripts

TRAIN_SCRIPT="$SCRIPTS_DIR/01_train.sh"
EVAL_SCRIPT="$SCRIPTS_DIR/02_eval.sh"
DATA_SCRIPT="$SCRIPTS_DIR/00_data_gen.sh"

# Optional data step
if [ -f "$DATA_SCRIPT" ]; then
    DATA_JOB=$(sbatch --parsable "$DATA_SCRIPT")
    echo "Submitted data gen: $DATA_JOB"
    TRAIN_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} "$TRAIN_SCRIPT")
else
    TRAIN_JOB=$(sbatch --parsable "$TRAIN_SCRIPT")
fi
echo "Submitted train: $TRAIN_JOB"

EVAL_JOB=$(sbatch --parsable --dependency=afterok:${TRAIN_JOB} "$EVAL_SCRIPT")
echo "Submitted eval: $EVAL_JOB"

echo ""
echo "Job chain:"
[ -n "${DATA_JOB:-}" ] && echo "  data_gen: $DATA_JOB"
echo "  train:    $TRAIN_JOB"
echo "  eval:     $EVAL_JOB"
echo ""
echo "Monitor with: squeue -u \$USER"
