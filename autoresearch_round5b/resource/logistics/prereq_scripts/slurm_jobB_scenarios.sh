#!/bin/bash
#SBATCH --job-name=r5_prereq_jobB_scenarios
#SBATCH --partition=expansion
#SBATCH --account=<account>
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --output=autoresearch_round5b/resource/logistics/prereq_scripts/logs/jobB_scenarios_%j.out
#SBATCH --error=autoresearch_round5b/resource/logistics/prereq_scripts/logs/jobB_scenarios_%j.err

# Job B — regenerate scenarios with V5 / δ=0.04 / boundary_safety_margin=0.5.
# Submit with: sbatch --dependency=afterok:<JOB_A_ID> slurm_jobB_scenarios.sh
# The scenario generator auto-writes a sidecar .config.yaml alongside the .pkl
# so that the collector (Job C) can mirror the env params at collection time.

set -e

REPO_ROOT=<repo-root>
cd "$REPO_ROOT"

module load python/3.11.6-gcc-13.2.0-fh6i4o3
source venv/bin/activate
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

mkdir -p data/imitation/forest

echo "Start: $(date)"
echo "Node: $(hostname)  Cores: $SLURM_CPUS_PER_TASK"

python src/navigation/imitation/expert_data/generate_scenarios/generate_scenarios_parallel.py \
    autoresearch_round5b/resource/logistics/prereq_scripts/scenario_regen_v5_30x30_d004.yaml

echo "End: $(date)"
echo "Outputs:"
ls -la data/imitation/forest/scenarios_30x30_v5*
