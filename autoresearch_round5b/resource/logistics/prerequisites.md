# Round 5 launch prerequisites

> Operational runbook for the setup tasks that block stream launch. These are done
> **outside** the 11-agent autoresearch loop — typically by the
> orchestrator-as-human, with one-off scripts. They are setup work, not part
> of the in-loop experiment cycle, and not part of the round5b-reproducible
> research spec. `program.md §8` carries a one-line index of these tasks and
> points here for the full procedures.
>
> See also: ADR 0011 (why prerequisites live here rather than in program.md)
> and ADR 0010 (G2 profile/no-ingest decision).

> **Renumbering (2026-05-31).** The original `P1–P7` IDs were replaced with
> kind-prefixed IDs after splitting into Corrective / Gates. ADR and
> `project.yaml` references to the old P-numbers resolve via this map:
>
> | old | new | task |
> |---|---|---|
> | P1 | **G1** | eval determinism check |
> | P2 | **C1** | re-collect V5 demos |
> | P3 | **G2** | kkanbu graph inspect/clean |
> | P4 | **C2** | action-history unit test |
> | P5 | **C3** | V5 eval configs (retired) |
> | P6 | **G3** | validate program.md |
> | P7 | **G4** | launch crons |

The items split into two kinds:

- **Corrective** (C1–C3) — one-off fixes for codebase-setup mistakes. Once
  done they are **retired from this checklist** (tombstoned). Their *correct*
  steady-state procedure lives in a durable doc (**CLAUDE.md**), not here.
- **Launch gates** (G1–G4) — verify-a-property / make-a-decision / operational
  tasks that stay until the streams launch.

All must reach done before the streams launch. There is **no required ordering** among
them — they touch disjoint systems. The one sequencing recommendation: run
**G2 (kkanbu graph) before the expensive C1 (demo collection)**, because G2 is
the only task with a halt-R5 branch — catch a broken graph before sinking
compute into demos.

---

## Corrective (retire when done; correct setup → CLAUDE.md)

### C1: Re-collect V5 demos — ✅ COMPLETE (2026-06-01, commits c9ae58b13 → 6e13c9684) — RETIRED

Wall clock: ~21.5 h end-to-end across 5 commits, mostly SLURM queue + Jobs A/B/C compute (~48 min of active editing across two evenings).

Target artifacts present at canonical paths under `data/imitation/forest/`:

- `scenarios_30x30_v5.pkl` (64 MB; 11,000 attempted / 10,407 plannable = 94.6%)
  + `scenarios_30x30_v5.config.yaml` sidecar
  (δ=0.04, boundary_safety_margin=0.5, 30×30 m, base_seed=42)
- `v5_clean.hdf5` (1.2 GB) — raw V5 demos
- `v5_clean_trajectory.hdf5` (1.5 GB) — horizon-10 waypoints
  (8,654,969 records; position denormalization applied)
- `v5_clean.config.yaml` — collector sidecar

Built via SLURM Jobs A (venv bootstrap) → B
(`generate_scenarios_parallel.py` with chunked save + resume) → C
(`collect_demos_vmap.py` + horizon-10 conversion). Lessons learned
(deprecated `jax[cuda12_pip]` extra, `MUJOCO_GL=egl` on gpu nodes, chunked
save for long parallel jobs, XLA constant-folding pathology, node-to-node
variance, `sbatch --parsable` for dependency chains) captured in
**CLAUDE.md (Cluster / SLURM)**.

The doc-drift `obstacle_inflation = 1.5` reference in the earlier
`program.md` was retired in c9ae58b13 — there is no separate inflation knob
in the demo pipeline. The expert's safety margin around obstacles is set at
scenario-gen time via `boundary_safety_margin` (A*'s clearance =
`obstacle_radius + boundary_safety_margin + robot_radius`); the collector
mirrors the env parameters from the scenario sidecar at collection time.
The hardcoded `obstacle_inflation = 0.6` in
`src/navigation/planning/forest_navigation_expert.py:40` is **dead code**
for this pipeline.

Steady-state demo-gen is documented in CLAUDE.md (Privileged Imitation
Learning) and CLAUDE.md (Cluster / SLURM). No further action.

### C2: V5 action-history unit test — ✅ COMPLETE (2026-05-31, commits c9ae58b13 → 674f6cc66) — RETIRED

Durable artifact: `tests/test_action_history.py`. Asserts the raw
pre-scaling action is stored in `state.info["hierarchical_velocity_commands"]`
— a regression guard for the V5 source-fix in commit 6f11e493d, where the
post-scaling velocity had been stored instead, corrupting the
action-history feature. 7 tests pass in ~5s; re-verified after the
unrelated V5V5 typo fix in 6e13c9684 (the test imports only
`hierarchical_navigation_wrapper`, not `fixed_obstacle_wrapper`). No
further action.

### C3: Create missing V5 eval configs — ✅ COMPLETE (2026-05-31, commit 4ce212c9a) — RETIRED

Streams 3-5 (`offline_rl`, `pil_control`, `pil_trajectory`) now have V5 eval
configs at `Go1NavigationForestEnvV5/{stream}/evaluation_config.py`. The
correct setup (these are **not** a naive copy of `pure_rl/` — PIL/offline
configs need the `pil_mode` / `iql_mode` / `trajectory_config` eval flags, or
the evaluator silently mis-loads the checkpoint) is documented in **CLAUDE.md
(Configuration System)**. No further action.

---

## Launch gates (keep until stream launch)

### G1: Eval determinism check — ✅ COMPLETE (2026-06-02, job 63976201) — RETIRED

PASS on attempt 3: 5 sequential V5 pure_rl evals on one P100 (`hpc-93-38`)
with `XLA_FLAGS=--xla_gpu_deterministic_ops=true` and
`JAX_DEFAULT_MATMUL_PRECISION=highest` produced **bit-identical**
composites — [75.5556, 75.5556, 75.5556, 75.5556, 75.5556] → **spread
0.00 pp** ≪ 0.30 pp threshold. Every density's success rate also
matched exactly across the 5 runs.

Diagnostic trail (attempt 1: 10.56 pp across 3 P100 nodes; attempt 2:
9.44 pp on the same P100 sequentially) is preserved in
`autoresearch_round5b/resource/logistics/g1_scripts/G1_REPORT.md`. The
root cause was non-deterministic XLA GPU reductions/atomics; the fix
is the two env vars above, at a ~2× wall-clock cost (~30 min/run
instead of ~15 min/run at reduced scope on P100).

**Operational consequence** — every R5 evaluation that needs the
determinism floor (anything informing a sub-2 pp claim per
`program.md §2`) MUST export those two env vars before invoking the
evaluator. `slurm_g1_xla_det.sh` is the reference template. This
operational note has been added to **CLAUDE.md (Cluster / SLURM)**.
No further G1 action.

### G2: Install and verify the `scientist` kkanbu profile

R5 uses the `scientist` profile from a repo-frozen snapshot (ADR 0014,
supersedes ADR 0010). **Do not ingest R5 docs into the graph** (program.md,
paper, resource docs — none of it; the no-ingest discipline from ADR 0010
carries forward). Project context reaches kkanbu through per-call prompt
scaffolding only (`program.md §6`).

**Status: DONE (install) — the `scientist` profile is installed and live at
`~/.kkanbu/profiles/scientist/knowledge.db` (54 nodes / 79 edges).** At launch
only the live verify remains (steps 0, 2–4); step 1 is fresh-machine bootstrap.

Bootstrap snapshot (frozen by filename per ADR 0014):
`round5_preparation/kkanbu_evaluate/new_profile/try1/interactions/interaction_017_after.db`
(47 nodes / 62 edges — the 2026-06-04 freeze baseline). The **live** profile R5
runs against has since grown to **54 / 79** via curious-interview turns after the
freeze (recorded: `round5_preparation/kkanbu_evaluate/scientist_live_20260624.db`).
The canonical was deliberately NOT re-frozen, so installing from it yields the
47/62 baseline, not the live 54/79.

Procedure:

0. **Precondition — `ANTHROPIC_API_KEY` reaches the kkanbu MCP server.** The
   kkanbu MCP subprocess reads the key from its env at spawn time
   (`kkanbu/server.py:228`). Edit `~/.claude.json`
   `mcpServers.kkanbu.env.ANTHROPIC_API_KEY` to set the key, then `/mcp`
   reconnect (or restart Claude Code) so the subprocess respawns with the
   new env. Verify:
   ```bash
   tr '\0' '\n' < /proc/$(pgrep -f "bin/kkanbu" | tail -1)/environ | grep -c '^ANTHROPIC_API_KEY='
   # expect: 1
   ```
   Skipping this step lets the read-only graph tools (status/visualize/of_who)
   pass, then the first `kkanbu_answer` call from any subagent fails with
   "`ANTHROPIC_API_KEY` not set" — a delayed-detection failure mode.

1. **(Fresh machine only) Bootstrap the profile.** Skip if `scientist` already
   exists. ⚠️ This installs the 47/62 baseline and would **DOWNGRADE** a live
   54/79 profile — do NOT run it over an existing profile unless you intend to
   reset (then restore from `scientist_live_20260624.db` to regain 54/79).
   ```bash
   mkdir -p ~/.kkanbu/profiles/scientist
   cp round5_preparation/kkanbu_evaluate/scientist_live_20260624.db \
      ~/.kkanbu/profiles/scientist/knowledge.db   # 54/79 live; use interaction_017_after.db for the 47/62 baseline
   ```
2. **Activate.** `mcp__kkanbu__kkanbu_of_who(action="login", username="scientist")`
3. **Verify graph state.** `mcp__kkanbu__kkanbu_status(user="scientist")` →
   expect **54 nodes / 79 edges** (the live R5 profile) at
   `/home/<user>/.kkanbu/profiles/scientist/knowledge.db`. (A 47/62 reading means
   the profile was bootstrapped from the older canonical — restore from
   `scientist_live_20260624.db`.)
4. **LLM-tool ping.** `mcp__kkanbu__kkanbu_answer(question="<R5-flavored
   probe>", learn=False)` → expect no error, non-empty `answer`,
   `confidence > 0.5` for a question that lands on R5-stance content (e.g.,
   the experiment-A-vs-B prompt from the 2026-06-04 sanity check returned
   `confidence=0.863`). Proves both that the API key reached the answer-LLM
   call and that retrieval surfaces high-confidence content.

**Contamination check (one-time, optional belt-and-suspenders).** ADR 0010's
prune target (`source=autoresearch` OR `debug_learning` from an autoresearch
session) still applies. If you've reason to suspect autoresearch contamination
in a future snapshot, run the SQL pattern against the canonical file *before*
copying it to `~/.kkanbu/profiles/scientist/knowledge.db`; the
`interaction_017_after.db` shipped here was generated by curious-interview
sessions and did not carry autoresearch sources.

**Halt branch.** If any of steps 0–4 fails irrecoverably (snapshot unreadable,
login refuses, status returns wrong shape, ping errors despite a present
API key, MCP server won't respawn): **halt R5** and recover ad-hoc. R5 does
NOT degrade to a graph-less fallback — that collapse would invalidate the
R5/R5b comparison (ADR 0013) the round is built to support.

### G3: Validate program.md — ✅ COMPLETE (2026-06-02) — RETIRED

Internal cross-reference audit (every `§X → §Y` pointer, project.yaml ↔
prose numbers, ADR 0003 / 0008 / 0009 / 0010 / 0011 ↔ corresponding
program.md sections, §6 subagent table ↔ `subagents/*.md`, §8 prereq IDs
↔ this file) all passed unchanged.

A codebase-path audit on §12 surfaced 6 doc-drift items (wrong reward
number, two non-existent implementation paths in §12.2, a half-implemented
algorithm list in §12.3, a phantom `VelocityPolicyNetwork` symbol in §12.4,
and a missing `src/navigation/` prefix in §12.5); all 6 were corrected in
the same commit as this retirement. Full audit + before/after for each
edit: `autoresearch_round5b/resource/logistics/g3_scripts/G3_REPORT.md`.
No further action.

### G4: Launch the two crons

Cron #1 nudges the orchestrator; Cron #2 runs the `maintainer` subagent.
Intervals come from `project.yaml crons` (defaults: 10 min / 20 min). Both
must be running before the streams launch and stay up until Round 5 completes.
See `program.md §6` for the cron roles.
