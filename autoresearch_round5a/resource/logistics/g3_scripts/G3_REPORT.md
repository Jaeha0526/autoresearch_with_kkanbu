# G3 — Validate program.md (2026-06-02)

> Status: **PASS** after 6 §12 doc-drift fixes. Internal cross-references
> were already clean; the codebase-path claims in §12 had drifted from the
> actual layout in `src/navigation/`. All edits applied in this same
> commit.

## What "validate program.md" covers

Per `prerequisites.md` G3: *internal consistency before launching streams.*
Operationally for R5b reproducibility, the file paths and class names cited
in program.md must also resolve in the current codebase — otherwise an
in-loop builder or a round5b vanilla-LLM consumer would chase missing
files. I audited both layers.

## Cross-reference checks (PASS — no edits)

| What | Check | Result |
|---|---|---|
| `§X → §Y` references inside program.md | every `§` pointer resolves to an existing section | OK |
| §2 weights / divisor | matches `project.yaml score.weights/divisor` | OK (1.0, 1.0, 1.0, 1.5, 2.0, 2.5 / 9.0) |
| §4.4 cratered threshold | matches `project.yaml seed_protocol.cratered_threshold_pct` | OK (10.0%) |
| §4.6 caps (5 ALGO / 3 review / 3 skip) | matches `project.yaml caps.*` | OK |
| §6 cron intervals (10 / 20 min) | matches `project.yaml crons.*` | OK |
| §3, §6 kkanbu profile + `learn=False` | matches `project.yaml kkanbu.*` | OK |
| §5 immutables (env, hidden sizes, room, density, sim-to-real, curriculum) | matches `project.yaml immutables.*` | OK |
| §4.1 stream list (11 entries, phase assignment, specificity) | matches `project.yaml streams[]` | OK |
| §6 subagent table (11 named subagents) | matches `subagents/*.md` (11 files) | OK |
| §2 reporting form ("mean ± stratified percentile bootstrap CI") | matches ADR 0003 decision | OK |
| §4.4 cratered-only gate | matches ADR 0008 | OK |
| §4.5 anchor-reference per-stream-class | matches ADR 0009 table | OK |
| §3, §6, §8 G2 kkanbu / halt branch | matches ADR 0010 | OK |
| §8 prereq externalization | matches ADR 0011 | OK |
| §8 prereq IDs (C1-C3, G1-G4) | matches `prerequisites.md` + ADR 0011 renumbering | OK |
| §8 "G2 before C1" sequencing | matches `prerequisites.md` recommendation | OK |
| §9 command paths (V5 training/eval configs, demo HDF5s) | every cited path resolves on disk | OK |
| §12.5 `TrajectoryPolicyNetwork` symbol | exists in `student_policy_network.py:125` | OK |
| §12 cross-section refs (§12.1-2 → §5 immutables; §12.6 → §4.4; §12.7 → §5; etc.) | resolve | OK |

## Codebase-path checks (FAILed before edits; 6 issues fixed)

| # | Where | Drift | Fix |
|---|---|---|---|
| 1 | §12.1 pure_rl | `collision_weight = -50` — wrong; the `-50` is the `fall` weight. Actual `pure_rl/training_config.py` has `collision=-10`, `fall=-50`. | Replaced reward block with the full default scale set from `training_config.py`, with `collision = -10` and `fall = -50` distinguished. |
| 2 | §12.2 privileged_rl | Implementation: `src/navigation/networks/asymmetric_ac.py` (or `training/privileged_rl/`). Neither file/dir exists; the asymmetry is env-side. | Rewrote to reference `src/navigation/envs/go1_navigation_forest_env_v5.py` (search `privileged_state`) and the V5 `privileged_rl/training_config.py`, with the explanation that the actor and critic differ by *what state they read from info*, not by network class. |
| 3 | §12.2 privileged_rl (distillation) | "Pipeline lives in `src/navigation/imitation/`" (too broad) | Tightened to `src/navigation/imitation/bc_trainer/`. |
| 4 | §12.3 offline_rl | "Available algorithms: IQL, CQL, TD3+BC, AWR / AWAC". Only IQL and CQL have trainers in `training/offline_rl/trainers/`; TD3+BC has actor/critic network parts only; AWR/AWAC are not in the codebase. | Listed IQL + CQL as wired, noted TD3+BC as half-implemented (networks only), AWR/AWAC as not implemented; flagged the wire-up cost for brainstormer slots that want them. Removed the TD3+BC default-hyperparameters bullet since the trainer isn't there to consume it. |
| 5 | §12.3 offline_rl (implementations) | `src/navigation/imitation/{iql,cql,td3_bc}.py` — files do not exist there | Replaced with `src/navigation/training/offline_rl/trainers/{iql_trainer,cql_trainer}.py` (sharing `base_offline_rl_trainer.py`). |
| 6 | §12.4 pil_control | `VelocityPolicyNetwork` in `student_policy_network.py` — symbol doesn't exist; the velocity-mode student uses the class named `StudentPolicyNetwork`. | Renamed to `StudentPolicyNetwork`, kept a one-line backward note for readers coming from older docs, and added the `src/navigation/configs/pil_forest_config.py` default-config pointer (parallel to §12.1/§12.2). |
| 7 | §12.5 pil_trajectory | `(configs/pil_forest_trajectory_config.py)` — wrong relative path; missing `src/navigation/` prefix | Corrected to `src/navigation/configs/pil_forest_trajectory_config.py`. |

(Numbered 1–7 for the table, but rolled up as "6 §12 fixes" in the summary
because items 2 + 3 are the same edit's two lines.)

## CLAUDE.md note (out of G3 scope)

CLAUDE.md's "Privileged Imitation Learning" subsection ("Velocity:
`VelocityPolicyNetwork` 75D → [512,256,128] → 3D") carries the same
phantom-class name flagged as item 6. CLAUDE.md is operator docs, not the
R5 reproducible spec, so this G3 pass does not touch it; flagging here so
it can be cleaned up in a routine docs sweep.

## Reproduction

```
# Internal cross-reference + codebase-path audit (manual, this report's body)
grep -E '\$\$\d+(\.\d+)?' autoresearch_round5a/program.md   # all section refs
# For each src path cited in program.md, verify with: test -e <path>
# Cross-check project.yaml numbers against the §2/§4.4/§4.6/§6 prose
```

There is no machine-runnable harness for this gate; G3 is one orchestrator
pass per substantive program.md edit. The cheap heuristic: if a future
edit changes a §number or adds a new file-path reference, re-run the path
existence check from the bottom of this file.

## Decision

G3: **PASS** after the 6 §12 edits. No remaining inconsistencies. Phase 1
is unblocked from the G3 axis.
