# ADR 0005: Delete paradigm research docs; fold anchors into program.md §12-13

## Status

Accepted — 2026-05-28

## Context

R3 and R4 carried 7 paradigm research docs under `resource/` (~1644 lines total):
- `online_rl_ppo_reward_shaping.md` (306 lines)
- `offline_rl_distribution_constraint.md` (128 lines)
- `imitation_learning_distribution_shift.md` (80 lines)
- `lidar_perception_architectures.md` (82 lines)
- `control_theory_pure_pursuit_maf.md` (102 lines)
- `generalization_as_design_principle.md` (109 lines)
- `about_playground_test.md` (391 lines)

These mixed two distinct contents:
1. **General knowledge** (textbook material — PPO equations, GAE, IQL's expectile loss, pure pursuit math) — already in any LLM's pretraining
2. **Project-specific anchors** (`collision_weight = -50`, asymmetric AC actor/critic split conventions, V5 obs layout, default IQL expectile, demo paths) — irreplaceable

Brainstormer was the only consumer (verified during audit; builder, debugger, reanalyzer all have explicit "do NOT read paradigm docs" rules). The websearcher subagent already provides recency + topic adaptability for general knowledge — paradigm docs and websearcher are redundant on the textbook front.

## Decision

**Delete** the 6 paradigm-specific docs and `about_playground_test.md`. **Fold** their content into program.md:

- **program.md §12 "Paradigm conventions"** (new): one subsection per stream. Project-specific anchors only — no textbook material. Example:

```markdown
### 12.1 pure_rl (PPO)
- Default config: src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/training_config.py
- Reward weighting: collision_weight = -50; velocity_smoothness_scale kkanbu-tunable
- Training steps: ~15M
- Asymmetric flag: false (symmetric critic)
```

- **program.md §13 "Project overview"** (new): distilled from about_playground_test.md. Project-specific framing for what kkanbu (and round5b's vanilla Claude) needs to understand the codebase.

`resource/` shrinks to just `logistics/` subfolder (slurm_rules, handoff_convention, code_structure, example_scripts).

Q5's frontmatter-on-paradigm-docs mechanism becomes moot — brainstormer just reads program.md §12.{stream_id} directly. No glob, no parse, no selection table.

## Consequences

- ✅ Single source of truth (program.md) for project conventions
- ✅ ~1244 lines deleted; ~400-600 lines added (distilled into §12-13)
- ✅ Brainstormer simpler: no per-stream resource selection, no frontmatter parsing
- ✅ Round5b symmetry preserved: program.md is identical input for kkanbu and vanilla-Claude variants
- ❌ program.md grows ~483 → ~900-1100 lines. Still readable; §12-13 can be skipped by protocol-focused readers
- ❌ One-time curation cost: ~half-day to extract anchors from R4's 7 docs
- ❌ Loses some textbook-style grounding text — relies on LLM pretraining to recover

## Alternatives considered

- **Copy R4 verbatim** (initial Q4 answer): rejected after Q10 realization that websearcher provides recency and base models provide textbook knowledge
- **Slim paradigm docs to anchors only (B)** (~400 lines across 6+1 files): rejected in favor of single-file consolidation; frontmatter machinery saved
- **Drop all paradigm docs; keep only about_playground_test.md (A)**: rejected — loses per-stream convention granularity
- **Keep paradigm docs as-is**: rejected — ~1644 lines of mostly-textbook maintenance debt
