#!/bin/bash
#SBATCH --job-name=exp_B{N}-C{S}_eval
#SBATCH --output={outputs_root}/{stream}/B{N}/logs/%x_%j.out
#SBATCH --error={outputs_root}/{stream}/B{N}/logs/%x_%j.err
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:nvidia_l40s:1   # this cluster REQUIRES a GPU type (bare `gpu:1` is rejected).
                                   # CHOOSE the type live per resource/logistics/gpu_selection.md:
                                   # never v100; fast tier (nvidia_h200/h100/nvidia_l40s) preferred;
                                   # p100 OK but then run this sweep as a per-density ARRAY (small+parallel).

# =============================================================================
# TEMPLATE — Density-sweep evaluation  (UNIFIED: ONE eval path for EVERY paradigm)
# =============================================================================
# HOW TO USE (experiment-builder) — READ THIS:
#
#   This is the ONLY eval path. The SAME command evaluates pure_rl, privileged_rl,
#   offline_rl, pil_control, pil_trajectory, and d06-d11. There is NO "PIL vs RL"
#   branch to choose. The old standalone harnesses
#   (src/navigation/imitation/evaluate_forest/eval_forest_student.py and
#    src/navigation/training/offline_rl/eval_offline_rl.py) are DEPRECATED — do not use them.
#
#   Fill the placeholders:
#     {stream} {N} {S}                     — from the card / orchestrator context
#     {project_root} {outputs_root} {venv} — from project.yaml (already absolutified)
#     {seeds}                              — training seeds to evaluate, space-separated:
#                                            "1 42 7" for a 3-seed batch-1+; "1" for single-seed.
#
#   What is AUTOMATIC — do NOT hand-configure these:
#     * Paradigm handling: the per-paradigm eval config
#       configs/Go1NavigationForestEnvV5/{stream}/evaluation_config.py already sets
#       pil_mode / iql_mode / policy_type / trajectory_config. You only point it at a checkpoint.
#     * action_history_len: evaluator.py AUTO-DERIVES it from the checkpoint's obs width
#       (env obs = 2 + 64 LIDAR + 3*k = 66 + 3k). You do NOT set action_history_len and you do
#       NOT pass any --obs-mask. An obs-contract guard fails the job loudly if widths can't match.
#     * Density sweep: main.py loops the 6 densities internally — no shell loop here.
#       --density-only keeps just that sweep (the composite/anchor comparison) and skips the
#       radius/room/shape generalization sweeps the config also defines.
#     * Eval seed = 2024 (fixed in evaluator.py). For a reproducible anchor/threshold, uncomment
#       the XLA determinism flags below.
#     * COMPOSITE = the WEIGHTED score from compute_composite_score.py
#       (weights 0.01:1 0.02:1 0.04:1 0.08:1.5 0.12:2 0.16:2.5, denom 9.0). A plain mean is NOT
#       the composite; always read composite_truthful from the composite.json this writes.
#
#   B0-anchor eval (one FIXED human-seeded checkpoint, not under training/seed_*/):
#     set SEEDS="1" and replace the CKPT line with the fixed anchor checkpoint path.
# =============================================================================

set -e

EVAL_CONFIG=configs/Go1NavigationForestEnvV5/{stream}/evaluation_config.py   # path RELATIVE to src/navigation
OUTPUT_DIR={outputs_root}/{stream}/B{N}
LOCO_CKPT={project_root}/example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080
SEEDS="{seeds}"

cd {project_root}/autoresearch_round5b/worktrees/{stream}/B{N}-E1   # eval uses THIS experiment's worktree code
mkdir -p "$OUTPUT_DIR"/eval "$OUTPUT_DIR"/logs

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export PYTHONUNBUFFERED=1
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
# Reproducible-anchor determinism (uncomment for B0 anchors / when a stable threshold matters):
# export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
# export JAX_DEFAULT_MATMUL_PRECISION=highest

module load cuda/12.2.1-gcc-11.3.1-sdqrj2e
source {venv}/bin/activate
VENV_SITE_PACKAGES="{venv}/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${VENV_SITE_PACKAGES}/nvidia/cusparse/lib:${VENV_SITE_PACKAGES}/nvidia/cublas/lib:${VENV_SITE_PACKAGES}/nvidia/cufft/lib:${VENV_SITE_PACKAGES}/nvidia/cusolver/lib:${VENV_SITE_PACKAGES}/nvidia/cudnn/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_runtime/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_cupti/lib:${VENV_SITE_PACKAGES}/nvidia/cuda_nvrtc/lib:${VENV_SITE_PACKAGES}/nvidia/nccl/lib:${VENV_SITE_PACKAGES}/nvidia/nvjitlink/lib:${VENV_SITE_PACKAGES}/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

echo "Start eval: $(date)"
for SEED in $SEEDS; do
    echo "==== seed $SEED ===="
    CKPT="$OUTPUT_DIR/training/seed_${SEED}/best"   # B0 anchor: replace with the fixed anchor checkpoint
    # ONE command — works for every paradigm (config carries the mode flags; k is auto-derived):
    python src/navigation/main.py evaluate "$EVAL_CONFIG" \
        --checkpoint "$CKPT" \
        --output-dir "$OUTPUT_DIR/eval/seed_${SEED}" \
        --density-only
    # WEIGHTED composite (cite composite_truthful from this file):
    python {project_root}/autoresearch_round5b/tools/compute_composite_score.py \
        --eval-dir "$OUTPUT_DIR/eval/seed_${SEED}/density" \
        --output "$OUTPUT_DIR/eval/seed_${SEED}/composite.json"
done
echo "End eval: $(date)  Output: $OUTPUT_DIR/eval"
