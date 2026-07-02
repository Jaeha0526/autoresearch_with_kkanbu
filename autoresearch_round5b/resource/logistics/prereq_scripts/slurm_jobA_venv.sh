#!/bin/bash
#SBATCH --job-name=r5_prereq_jobA_venv
#SBATCH --partition=expansion
#SBATCH --account=<account>
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=autoresearch_round5b/resource/logistics/prereq_scripts/logs/jobA_venv_%j.out
#SBATCH --error=autoresearch_round5b/resource/logistics/prereq_scripts/logs/jobA_venv_%j.err

# Job A — venv bootstrap.
# Inline equivalent of setup.sh's full_setup minus the apt/sudo steps that
# don't work on SLURM compute nodes. Creates ./venv in the repo root and
# pip-installs requirements.txt (which already pins jax[cuda12_pip]).

set -e

REPO_ROOT=<repo-root>
cd "$REPO_ROOT"

module load python/3.11.6-gcc-13.2.0-fh6i4o3

echo "Start: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python3.11) -> $(python3.11 --version)"

if [ -d venv ]; then
    echo "venv already exists; not recreating. To rebuild, delete venv/ and resubmit."
else
    python3.11 -m venv venv
fi

source venv/bin/activate
echo "Active python: $(which python) -> $(python --version)"

pip install --upgrade pip
pip install -r requirements.txt

# requirements.txt pins `jax[cuda12_pip]` which is a deprecated extra — pip
# silently falls back to vanilla CPU jax. Force-install the current CUDA
# extra so Job C's GPU allocation isn't wasted. Bundled CUDA libs land
# under venv/lib/.../site-packages/nvidia/, which activate.sh wires into
# LD_LIBRARY_PATH for Job C.
pip install --upgrade "jax[cuda12]"

# Sanity check: imports work. (Note: mujoco-mjx installs as a submodule of
# mujoco, so the import is `from mujoco import mjx`, not `import mujoco_mjx`.)
# Device check would return CPU here because Job A runs on the `expansion`
# (CPU) partition — GPU presence is verified later in Job C.
python -c "import jax, brax, mujoco; from mujoco import mjx; print('jax', jax.__version__); print('brax', brax.__version__); print('mujoco', mujoco.__version__)"

echo "End: $(date)"
