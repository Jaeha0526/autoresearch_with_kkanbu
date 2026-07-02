# Universal context (read at startup; memoize)

Every subagent reads these at the top of its run and keeps them in memory for the duration of the invocation. Do NOT re-read mid-run.

## 1. project.yaml — resolve runtime variables

Parse `${ROUND_ROOT}/project.yaml` and resolve the path variables your subagent will reference.

**Path portability**: `project.yaml`'s `paths:` section holds entries relative
to `${PROJECT_ROOT}` (the playground_test repo root), NOT absolute paths.
The preamble below auto-detects `${PROJECT_ROOT}` via `git rev-parse` and
absolutifies every path. This lets any user who has cloned `playground_test`
run autoresearch from their own checkout without editing `project.yaml`.
(See ADR 0001 for the broader Layer-A externalization rationale.)

A minimal preamble that subagents can paste:

```bash
# Auto-detect PROJECT_ROOT from the current git checkout (portable across users)
PROJECT_ROOT="$(git rev-parse --show-toplevel)"
ROUND_ROOT="${PROJECT_ROOT}/autoresearch_round5a"

eval "$(PROJECT_ROOT="${PROJECT_ROOT}" python3 - <<'PY'
import os, yaml
cfg = yaml.safe_load(open(f"{os.environ['PROJECT_ROOT']}/autoresearch_round5a/project.yaml"))
root = os.environ["PROJECT_ROOT"]
print(f'PROJECT_ROOT={root}')
for k, v in cfg["paths"].items():
    # Absolutify each path-key relative to PROJECT_ROOT
    abs_path = v if os.path.isabs(v) else os.path.normpath(os.path.join(root, v))
    print(f'{k.upper()}={abs_path}')
print(f'KKANBU_PROFILE={cfg["kkanbu"]["profile"]}')
print(f'KKANBU_LEARN_FLAG={str(cfg["kkanbu"]["learn_flag"]).lower()}')
print(f'CRATERED_THRESHOLD_PCT={cfg["seed_protocol"]["cratered_threshold_pct"]}')
print(f'SLURM_ALGO_CAP={cfg["caps"]["slurm_algo_attempts"]}')
print(f'REVIEW_FAIL_CAP={cfg["caps"]["review_fail_attempts"]}')
print(f'STREAM_ABANDON_CAP={cfg["caps"]["consecutive_skips_for_stream_abandonment"]}')
PY
)"
```

After this, `${PROJECT_ROOT}`, `${ROUND_ROOT}`, `${OUTPUTS_ROOT}`, `${VENV}`, `${LOCOMOTION_CHECKPOINT}`, `${DEMO_DATASET}`, `${DEMO_DATASET_TRAJECTORY}`, `${KKANBU_PROFILE}`, etc. are available (all absolute).

## 2. program.md

Read `${ROUND_ROOT}/program.md` once. Sections every subagent needs:
- §1 Goal
- §4 Structure (streams, phases, batches, multi-seed)
- §5 Fair-comparison rules (immutables — these govern every edit)
- §6 Subagent roster
- §12 Paradigm conventions (project-specific anchors per stream)
- §13 Project overview

Subagent-specific section reads (e.g., builder also reads §9 training commands) go in the subagent's §1a.

## 3. Other shared partials

Read these only if your subagent needs them:

| Partial | Read if you |
|---|---|
| `handoff_convention.md` | Read/write handoff memos in `<worktree>/notes/` |
| `kkanbu_discipline.md` | Call `mcp__kkanbu__kkanbu_*` |
| `card_update.md` | Edit experiment card JSON |
| `return_format.md` | (Every subagent — defines the return format to the orchestrator) |
| `pre_return_checklist.md` | (Every subagent — defines the pre-return verification shape) |
| `env_activation.md` | Run python/bash that needs PYTHONPATH, JAX flags, etc. |

## 4. Subagent-specific context

After the universal reads, each subagent has its own §1a listing additional reads (e.g., the card it's operating on, prior handoffs, specific config files). Those live in the subagent's prompt, not here.
