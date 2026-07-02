# ADR 0001: Externalize project-specific config to project.yaml (Layer A)

## Status

Accepted — 2026-05-28

## Context

Every R4 subagent prompt hardcoded ~12 instances each of:
- Jaeha's absolute paths (`<repo-root>/...`)
- The kkanbu profile name (`jaeha_not_advisor`)
- The 11 stream names and the 3-phase / 4-batch structure
- Fair-comparison immutables (Go1, LIDAR, 30×30 m, MLP `(512,256,128)`, 6 densities, composite weights, V5 env)
- Per-stream kkanbu prompt text (different for each of 11 streams)

The audit found **59 hardcoded paths across the 7 audited subagents alone**. The full subagent suite has more. This makes the subagent system unusable in any `playground_test` repo other than Jaeha's — a stated requirement during the grilling session.

## Decision

Externalize all project-specific configuration into a single `autoresearch_round5b/project.yaml`. Subagents read it at startup (via `yq` or `python -c 'yaml.load'`) and use the values inline; no Jinja/envsubst layer.

`project.yaml` contains, at minimum:
- `paths`: project root, output root, locomotion checkpoint, venv path
- `kkanbu`: profile name
- `streams`: stream definitions (name → phase, specificity, paradigm tag)
- `phases`: phase composition (which streams belong to which phase)
- `immutables`: fair-comparison constraints (LIDAR only, MLP sizes, env name, no curriculum, etc.)
- `score`: densities + weights + divisor
- `gates`: cratered-seed threshold (10%), review-FAIL cap (3), stream-abandonment threshold (3 consecutive skips), SLURM ALGO cap (5)

Hand-written prose (program.md) and the config (project.yaml) **coexist**: prose references the config for the machine-readable bits; config doesn't try to encode protocol or rationale.

## Consequences

- ✅ Subagents become portable across any `playground_test` repo (different researcher, different cluster, different stream definitions)
- ✅ Single source of truth for paths, profile, immutables
- ✅ Enables future Layer B (any-robotics-RL) without rewriting prompts
- ❌ Subagents need a small YAML parser invocation at startup (~5 lines of preamble)
- ❌ Reviewers must read project.yaml alongside the subagent prompt to understand what runs
- ❌ Slightly worse "single-file inspectability" of subagent prompts

## Alternatives considered

- **Layer B (any robotics RL project)**: rejected for now — requires stripping Go1/LIDAR/density vocabulary from prompts; only worth doing if a second robotics project is queued. Door left open by the Layer A structure.
- **Layer C (any scientific experiment)**: rejected — subagents become near-empty scaffolds; degrades R5 for a hypothetical future.
- **Jinja render step** (build templates + partials → final .md files): rejected — subagents already read external context at runtime; adding a build step is unnecessary tooling.
- **Status quo (hardcoded)**: rejected — fails the "any playground_test repo" requirement.
