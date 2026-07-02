#!/bin/bash
# =============================================================================
# Submit all MAF0 (min_alignment_factor=0.0) training and evaluation jobs
# =============================================================================
# This script submits jobs with SLURM dependencies so they execute in order:
#   0. Collect expert data with min_alignment_factor=0.0 (if needed)
#   0a. Convert to trajectory format (depends on data collection)
#   2. Train PIL Trajectory MLP on MAF0 data (depends on trajectory conversion)
#   3. Train PIL Trajectory Attention on MAF0 data (depends on trajectory conversion)
#   4-4d. Evaluate PIL Trajectory MLP (depends on MLP training)
#   5-5d. Evaluate PIL Trajectory Attention (depends on Attention training)
#
# Usage:
#   cd <repo-root>
#   bash experiment_for_paper/round4-V3-env/scripts/maf0/submit_all_maf0.sh
# =============================================================================

set -e
cd <repo-root>

SCRIPTS_DIR="experiment_for_paper/round4-V3-env/scripts/maf0"
VELOCITY_DATA="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_with_positions.hdf5"
TRAJ_DATA="experiment_for_paper/round4-V3-env/data/astar_demos_30x30_v3_maf0_trajectories_h10.hdf5"

mkdir -p logs/round4-V3-maf0

echo "=============================================="
echo "Round 4 V3 MAF0: Submit All Jobs"
echo "  min_alignment_factor=0.0 experiment"
echo "  Methods: PIL Trajectory MLP + PIL Trajectory Attention"
echo "=============================================="
echo ""

# ============================================================
# Step 0: Data collection (if needed)
# ============================================================
if [ -f "$VELOCITY_DATA" ]; then
    echo "[SKIP] Velocity data already exists: $VELOCITY_DATA"
    DATA_JOB=""
else
    DATA_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/0_collect_data_maf0.sh")
    echo "[SUBMITTED] Data collection: Job $DATA_JOB"
fi

# ============================================================
# Step 0a: Trajectory conversion (depends on data collection)
# ============================================================
if [ -f "$TRAJ_DATA" ]; then
    echo "[SKIP] Trajectory data already exists: $TRAJ_DATA"
    TRAJ_JOB=""
else
    if [ -n "$DATA_JOB" ]; then
        TRAJ_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} "${SCRIPTS_DIR}/0a_generate_trajectory_data_maf0.sh")
        echo "[SUBMITTED] Trajectory conversion: Job $TRAJ_JOB (after data: $DATA_JOB)"
    else
        TRAJ_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/0a_generate_trajectory_data_maf0.sh")
        echo "[SUBMITTED] Trajectory conversion: Job $TRAJ_JOB"
    fi
fi

echo ""

# ============================================================
# Step 2: PIL Trajectory MLP training (depends on trajectory conversion)
# ============================================================
if [ -n "$TRAJ_JOB" ]; then
    TRAJ_TRAIN_JOB=$(sbatch --parsable --dependency=afterok:${TRAJ_JOB} "${SCRIPTS_DIR}/2_train_pil_trajectory_mlp_maf0.sh")
    echo "[SUBMITTED] PIL Trajectory MLP training: Job $TRAJ_TRAIN_JOB (after traj data: $TRAJ_JOB)"
elif [ -n "$DATA_JOB" ]; then
    TRAJ_TRAIN_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} "${SCRIPTS_DIR}/2_train_pil_trajectory_mlp_maf0.sh")
    echo "[SUBMITTED] PIL Trajectory MLP training: Job $TRAJ_TRAIN_JOB (after data: $DATA_JOB)"
else
    TRAJ_TRAIN_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/2_train_pil_trajectory_mlp_maf0.sh")
    echo "[SUBMITTED] PIL Trajectory MLP training: Job $TRAJ_TRAIN_JOB"
fi

# ============================================================
# Step 3: PIL Trajectory Attention training (depends on trajectory conversion)
# ============================================================
if [ -n "$TRAJ_JOB" ]; then
    ATTN_TRAIN_JOB=$(sbatch --parsable --dependency=afterok:${TRAJ_JOB} "${SCRIPTS_DIR}/3_train_pil_trajectory_attention_maf0.sh")
    echo "[SUBMITTED] PIL Trajectory Attention training: Job $ATTN_TRAIN_JOB (after traj data: $TRAJ_JOB)"
elif [ -n "$DATA_JOB" ]; then
    ATTN_TRAIN_JOB=$(sbatch --parsable --dependency=afterok:${DATA_JOB} "${SCRIPTS_DIR}/3_train_pil_trajectory_attention_maf0.sh")
    echo "[SUBMITTED] PIL Trajectory Attention training: Job $ATTN_TRAIN_JOB (after data: $DATA_JOB)"
else
    ATTN_TRAIN_JOB=$(sbatch --parsable "${SCRIPTS_DIR}/3_train_pil_trajectory_attention_maf0.sh")
    echo "[SUBMITTED] PIL Trajectory Attention training: Job $ATTN_TRAIN_JOB"
fi

echo ""

# ============================================================
# Step 2.5: Create checkpoint symlinks after training
# ============================================================
# The eval configs expect checkpoints at <save_dir>/checkpoints/best
# but the training scripts create timestamped subdirectories.
# Create symlink jobs to bridge this gap.

TRAJ_SYMLINK_JOB=$(sbatch --parsable --dependency=afterok:${TRAJ_TRAIN_JOB} --wrap="
cd <repo-root>
TRAJ_DIR=experiment_for_paper/round4-V3-env/pil_trajectory_maf0/training
mkdir -p \${TRAJ_DIR}/checkpoints
BEST=\$(find \${TRAJ_DIR} -path '*/bc_trajectory_training_*/checkpoints/best' -type d | head -1)
if [ -n \"\$BEST\" ] && [ ! -e \${TRAJ_DIR}/checkpoints/best ]; then
    ln -s \$(readlink -f \$BEST) \${TRAJ_DIR}/checkpoints/best
    echo 'Created symlink: '\${TRAJ_DIR}/checkpoints/best' -> '\$BEST
else
    echo 'Symlink already exists or no best checkpoint found'
fi
" --job-name=r4v3_maf0_traj_symlink --output=logs/round4-V3-maf0/%x_%j.out --time=00:05:00 --mem=1G --cpus-per-task=1)
echo "[SUBMITTED] PIL Trajectory MLP symlink: Job $TRAJ_SYMLINK_JOB (after training: $TRAJ_TRAIN_JOB)"

ATTN_SYMLINK_JOB=$(sbatch --parsable --dependency=afterok:${ATTN_TRAIN_JOB} --wrap="
cd <repo-root>
ATTN_DIR=experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0/training
mkdir -p \${ATTN_DIR}/checkpoints
BEST=\$(find \${ATTN_DIR} -path '*/bc_trajectory_training_*/checkpoints/best' -type d | head -1)
if [ -n \"\$BEST\" ] && [ ! -e \${ATTN_DIR}/checkpoints/best ]; then
    ln -s \$(readlink -f \$BEST) \${ATTN_DIR}/checkpoints/best
    echo 'Created symlink: '\${ATTN_DIR}/checkpoints/best' -> '\$BEST
else
    echo 'Symlink already exists or no best checkpoint found'
fi
" --job-name=r4v3_maf0_attn_symlink --output=logs/round4-V3-maf0/%x_%j.out --time=00:05:00 --mem=1G --cpus-per-task=1)
echo "[SUBMITTED] PIL Trajectory Attention symlink: Job $ATTN_SYMLINK_JOB (after training: $ATTN_TRAIN_JOB)"

echo ""

# ============================================================
# Step 4: PIL Trajectory MLP evaluations (depend on symlink job)
# ============================================================
TRAJ_EVAL_BASELINE=$(sbatch --parsable --dependency=afterok:${TRAJ_SYMLINK_JOB} "${SCRIPTS_DIR}/4_eval_pil_trajectory_mlp_maf0_baseline.sh")
echo "[SUBMITTED] PIL Trajectory MLP baseline eval: Job $TRAJ_EVAL_BASELINE (after symlink: $TRAJ_SYMLINK_JOB)"

TRAJ_EVAL_ROOMS=$(sbatch --parsable --dependency=afterok:${TRAJ_SYMLINK_JOB} "${SCRIPTS_DIR}/4a_eval_pil_trajectory_mlp_maf0_room_sizes.sh")
echo "[SUBMITTED] PIL Trajectory MLP room sizes eval: Job $TRAJ_EVAL_ROOMS (after symlink: $TRAJ_SYMLINK_JOB)"

TRAJ_EVAL_DENSITY=$(sbatch --parsable --dependency=afterok:${TRAJ_SYMLINK_JOB} "${SCRIPTS_DIR}/4b_eval_pil_trajectory_mlp_maf0_densities.sh")
echo "[SUBMITTED] PIL Trajectory MLP density eval: Job $TRAJ_EVAL_DENSITY (after symlink: $TRAJ_SYMLINK_JOB)"

TRAJ_EVAL_SHAPES=$(sbatch --parsable --dependency=afterok:${TRAJ_SYMLINK_JOB} "${SCRIPTS_DIR}/4c_eval_pil_trajectory_mlp_maf0_shapes.sh")
echo "[SUBMITTED] PIL Trajectory MLP shapes eval: Job $TRAJ_EVAL_SHAPES (after symlink: $TRAJ_SYMLINK_JOB)"

TRAJ_EVAL_OBSSIZE=$(sbatch --parsable --dependency=afterok:${TRAJ_SYMLINK_JOB} "${SCRIPTS_DIR}/4d_eval_pil_trajectory_mlp_maf0_obstacle_sizes.sh")
echo "[SUBMITTED] PIL Trajectory MLP obstacle sizes eval: Job $TRAJ_EVAL_OBSSIZE (after symlink: $TRAJ_SYMLINK_JOB)"

echo ""

# ============================================================
# Step 5: PIL Trajectory Attention evaluations (depend on symlink job)
# ============================================================
ATTN_EVAL_BASELINE=$(sbatch --parsable --dependency=afterok:${ATTN_SYMLINK_JOB} "${SCRIPTS_DIR}/5_eval_pil_trajectory_attention_maf0_baseline.sh")
echo "[SUBMITTED] PIL Trajectory Attention baseline eval: Job $ATTN_EVAL_BASELINE (after symlink: $ATTN_SYMLINK_JOB)"

ATTN_EVAL_ROOMS=$(sbatch --parsable --dependency=afterok:${ATTN_SYMLINK_JOB} "${SCRIPTS_DIR}/5a_eval_pil_trajectory_attention_maf0_room_sizes.sh")
echo "[SUBMITTED] PIL Trajectory Attention room sizes eval: Job $ATTN_EVAL_ROOMS (after symlink: $ATTN_SYMLINK_JOB)"

ATTN_EVAL_DENSITY=$(sbatch --parsable --dependency=afterok:${ATTN_SYMLINK_JOB} "${SCRIPTS_DIR}/5b_eval_pil_trajectory_attention_maf0_densities.sh")
echo "[SUBMITTED] PIL Trajectory Attention density eval: Job $ATTN_EVAL_DENSITY (after symlink: $ATTN_SYMLINK_JOB)"

ATTN_EVAL_SHAPES=$(sbatch --parsable --dependency=afterok:${ATTN_SYMLINK_JOB} "${SCRIPTS_DIR}/5c_eval_pil_trajectory_attention_maf0_shapes.sh")
echo "[SUBMITTED] PIL Trajectory Attention shapes eval: Job $ATTN_EVAL_SHAPES (after symlink: $ATTN_SYMLINK_JOB)"

ATTN_EVAL_OBSSIZE=$(sbatch --parsable --dependency=afterok:${ATTN_SYMLINK_JOB} "${SCRIPTS_DIR}/5d_eval_pil_trajectory_attention_maf0_obstacle_sizes.sh")
echo "[SUBMITTED] PIL Trajectory Attention obstacle sizes eval: Job $ATTN_EVAL_OBSSIZE (after symlink: $ATTN_SYMLINK_JOB)"

echo ""
echo "=============================================="
echo "All MAF0 jobs submitted!"
echo ""
echo "Job chain:"
echo "  Data: ${DATA_JOB:-SKIPPED} -> Traj conv: ${TRAJ_JOB:-SKIPPED}"
echo "  PIL Traj MLP:    Train ${TRAJ_TRAIN_JOB} -> Symlink ${TRAJ_SYMLINK_JOB} -> Evals ${TRAJ_EVAL_BASELINE},${TRAJ_EVAL_ROOMS},${TRAJ_EVAL_DENSITY},${TRAJ_EVAL_SHAPES},${TRAJ_EVAL_OBSSIZE}"
echo "  PIL Traj Attn:   Train ${ATTN_TRAIN_JOB} -> Symlink ${ATTN_SYMLINK_JOB} -> Evals ${ATTN_EVAL_BASELINE},${ATTN_EVAL_ROOMS},${ATTN_EVAL_DENSITY},${ATTN_EVAL_SHAPES},${ATTN_EVAL_OBSSIZE}"
echo ""
echo "Monitor with: squeue -u \$(whoami)"
echo "=============================================="
