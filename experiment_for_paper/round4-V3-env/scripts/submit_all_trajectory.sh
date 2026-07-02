#!/bin/bash
# =============================================================================
# Submit all PIL Trajectory training and evaluation jobs for Round 4 V3
# =============================================================================
# This script submits jobs with SLURM dependencies so they execute in order:
#   1. Generate trajectory data (if needed)
#   2. Train PIL Trajectory MLP + PIL Trajectory Attention (in parallel)
#   3. Run generalizability evaluations (after respective training completes)
#
# Usage:
#   cd <repo-root>
#   bash experiment_for_paper/round4-V3-env/scripts/submit_all_trajectory.sh
# =============================================================================

set -e
cd <repo-root>

SCRIPTS_DIR="experiment_for_paper/round4-V3-env/scripts"
TRAJ_DATA="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_trajectories_h10.hdf5"

mkdir -p logs/round4-V3

echo "=============================================="
echo "Round 4 V3: Submit All PIL Trajectory Jobs"
echo "=============================================="
echo ""

# Step 0: Generate trajectory data (if needed)
if [ -f "$TRAJ_DATA" ]; then
    echo "Trajectory data already exists. Skipping data generation."
    echo ""

    # Submit training directly
    MLP_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/1_train_pil_trajectory_mlp.sh")
    echo "Submitted PIL Trajectory MLP training: Job $MLP_JOB"

    ATTN_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/2_train_pil_trajectory_attention.sh")
    echo "Submitted PIL Trajectory Attention training: Job $ATTN_JOB"
else
    echo "Trajectory data not found. Submitting data generation first."
    DATA_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/0_generate_trajectory_data.sh")
    echo "Submitted data generation: Job $DATA_JOB"

    # Submit training with dependency on data generation
    MLP_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} "${SCRIPTS_DIR}/1_train_pil_trajectory_mlp.sh")
    echo "Submitted PIL Trajectory MLP training: Job $MLP_JOB (after data: $DATA_JOB)"

    ATTN_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} "${SCRIPTS_DIR}/2_train_pil_trajectory_attention.sh")
    echo "Submitted PIL Trajectory Attention training: Job $ATTN_JOB (after data: $DATA_JOB)"
fi

echo ""

# Step 3: Submit MLP evaluations (after MLP training)
MLP_EVAL_BASELINE=$(sbatch --parsable --dependency=afterok:${MLP_JOB} "${SCRIPTS_DIR}/3_eval_pil_trajectory_mlp_baseline.sh")
echo "Submitted MLP baseline eval: Job $MLP_EVAL_BASELINE (after training: $MLP_JOB)"

MLP_EVAL_ROOMS=$(sbatch --parsable --dependency=afterok:${MLP_JOB} "${SCRIPTS_DIR}/3a_eval_pil_trajectory_mlp_room_sizes.sh")
echo "Submitted MLP room sizes eval: Job $MLP_EVAL_ROOMS (after training: $MLP_JOB)"

MLP_EVAL_DENSITY=$(sbatch --parsable --dependency=afterok:${MLP_JOB} "${SCRIPTS_DIR}/3b_eval_pil_trajectory_mlp_densities.sh")
echo "Submitted MLP density eval: Job $MLP_EVAL_DENSITY (after training: $MLP_JOB)"

MLP_EVAL_SHAPES=$(sbatch --parsable --dependency=afterok:${MLP_JOB} "${SCRIPTS_DIR}/3c_eval_pil_trajectory_mlp_shapes.sh")
echo "Submitted MLP shapes eval: Job $MLP_EVAL_SHAPES (after training: $MLP_JOB)"

MLP_EVAL_OBSSIZE=$(sbatch --parsable --dependency=afterok:${MLP_JOB} "${SCRIPTS_DIR}/3d_eval_pil_trajectory_mlp_obstacle_sizes.sh")
echo "Submitted MLP obstacle sizes eval: Job $MLP_EVAL_OBSSIZE (after training: $MLP_JOB)"

echo ""

# Step 5: Submit Attention evaluations (after Attention training)
ATTN_EVAL_BASELINE=$(sbatch --parsable --dependency=afterok:${ATTN_JOB} "${SCRIPTS_DIR}/5_eval_pil_trajectory_attention_baseline.sh")
echo "Submitted Attention baseline eval: Job $ATTN_EVAL_BASELINE (after training: $ATTN_JOB)"

ATTN_EVAL_ROOMS=$(sbatch --parsable --dependency=afterok:${ATTN_JOB} "${SCRIPTS_DIR}/5a_eval_pil_trajectory_attention_room_sizes.sh")
echo "Submitted Attention room sizes eval: Job $ATTN_EVAL_ROOMS (after training: $ATTN_JOB)"

ATTN_EVAL_DENSITY=$(sbatch --parsable --dependency=afterok:${ATTN_JOB} "${SCRIPTS_DIR}/5b_eval_pil_trajectory_attention_densities.sh")
echo "Submitted Attention density eval: Job $ATTN_EVAL_DENSITY (after training: $ATTN_JOB)"

ATTN_EVAL_SHAPES=$(sbatch --parsable --dependency=afterok:${ATTN_JOB} "${SCRIPTS_DIR}/5c_eval_pil_trajectory_attention_shapes.sh")
echo "Submitted Attention shapes eval: Job $ATTN_EVAL_SHAPES (after training: $ATTN_JOB)"

ATTN_EVAL_OBSSIZE=$(sbatch --parsable --dependency=afterok:${ATTN_JOB} "${SCRIPTS_DIR}/5d_eval_pil_trajectory_attention_obstacle_sizes.sh")
echo "Submitted Attention obstacle sizes eval: Job $ATTN_EVAL_OBSSIZE (after training: $ATTN_JOB)"

echo ""
echo "=============================================="
echo "All jobs submitted! Monitor with: squeue -u \$(whoami)"
echo "=============================================="
