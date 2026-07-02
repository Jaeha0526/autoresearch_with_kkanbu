#!/bin/bash
# =============================================================================
# Round 3: Submit All PIL Trajectory (V2) Generalizability Tests in Parallel
# =============================================================================
# Submits both MLP and Attention model evaluations.
# All tests can run independently since they use existing trained checkpoints.
#
# Usage:
#   bash experiment_for_paper/round3/scripts/submit_all_generalizability.sh
# =============================================================================

set -e
cd <repo-root>

echo "=============================================="
echo "Round 3: Submitting PIL Trajectory (V2) Generalizability Tests"
echo "=============================================="
echo ""

echo "--- MLP Model ---"
JOB1=$(sbatch --parsable experiment_for_paper/round3/scripts/pil_trajectory/eval_density.sh)
echo "Submitted pil_trajectory/eval_density.sh: Job $JOB1"

JOB2=$(sbatch --parsable experiment_for_paper/round3/scripts/pil_trajectory/eval_obstacle_size.sh)
echo "Submitted pil_trajectory/eval_obstacle_size.sh: Job $JOB2"

JOB3=$(sbatch --parsable experiment_for_paper/round3/scripts/pil_trajectory/eval_shape.sh)
echo "Submitted pil_trajectory/eval_shape.sh: Job $JOB3"

echo ""
echo "--- Attention Model ---"
JOB4=$(sbatch --parsable experiment_for_paper/round3/scripts/pil_trajectory_attention/eval_density.sh)
echo "Submitted pil_trajectory_attention/eval_density.sh: Job $JOB4"

JOB5=$(sbatch --parsable experiment_for_paper/round3/scripts/pil_trajectory_attention/eval_obstacle_size.sh)
echo "Submitted pil_trajectory_attention/eval_obstacle_size.sh: Job $JOB5"

JOB6=$(sbatch --parsable experiment_for_paper/round3/scripts/pil_trajectory_attention/eval_shape.sh)
echo "Submitted pil_trajectory_attention/eval_shape.sh: Job $JOB6"

echo ""
echo "=============================================="
echo "All Round 3 jobs submitted!"
echo "MLP Jobs: $JOB1, $JOB2, $JOB3"
echo "Attention Jobs: $JOB4, $JOB5, $JOB6"
echo ""
echo "Monitor with: squeue -u $USER"
echo "=============================================="
