# Environment activation incantation

Standard environment activation for subagents that run Python or Bash in the worktree:

```bash
cd <worktree>   # or ${ROUND_ROOT} for non-worktree subagents
source ${VENV}/bin/activate
export PYTHONPATH="${PROJECT_ROOT}/src:${ROUND_ROOT}/tools:$PYTHONPATH"
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3  # leave room for interactive jobs
```

Path variables come from `project.yaml` (resolved per `_shared/universal_context.md`).

## GPU-warning policy

GPU warnings (`Could not find cuda drivers`) on login nodes are **EXPECTED**. All subagent-side analysis is CPU-only. Do **NOT** abort because of GPU warnings.

## GPU spec for SBATCH

GPU spec (partition, gres, H200 specifics) is centralized in `${ROUND_ROOT}/resource/logistics/slurm_rules.md`. Subagents that write SBATCH scripts read it. Do not inline H200 spec text — it changes if/when the cluster adds new GPU types, and we want one place to update.

## Subagents that need this

| Subagent | Why |
|---|---|
| `experiment-builder` | Smoke-tests, writes SBATCH scripts |
| `experiment-debugger` | Reruns Python diagnostics, edits scripts |
| `experiment-initial-analyzer` | Parses training/eval outputs, computes composite |
| `experiment-mechanism-analyzer` | Runs analysis scripts in scratchpad |

Subagents that only manipulate markdown/JSON (`experiment-starter`, `code-reviewer`, `brainstormer`, `maintainer`, `advisor-consult`) do NOT need to source the env.
