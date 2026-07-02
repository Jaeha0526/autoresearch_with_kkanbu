# ADR 0011: Launch prerequisites move out of program.md into resource/logistics/

## Status

Accepted — 2026-05-31

## Context

`program.md` is the "Universal guideline for every agent in Round 5" — the
11 in-loop subagents plus the round5b vanilla-LLM consumer that must
reproduce the round from the same spec. Its §8 carried the full P1–P7
launch-prerequisite runbook: eval-determinism check, V5 demo re-collection,
kkanbu-graph inspection/prune, an action-history unit test, missing eval
configs, a self-consistency check, and cron launch.

§8's own preamble already declared these tasks "done *outside* the 11-agent
autoresearch loop … setup work, not part of the in-loop experiment cycle,"
and §11 states that "operational detail lives in `subagents/` and
`resource/logistics/`." So by program.md's own taxonomy, the §8 runbook was
misfiled: it is orchestrator-as-human setup, not in-loop guideline, and not
content a round5b vanilla LLM ever executes (P3 prunes a kkanbu graph, P6
validates program.md itself, P7 launches crons — none are research-spec
steps the round5b consumer reproduces).

`resource/logistics/` already holds exactly this class of operational detail
(`slurm_rules.md`, `code_structure.md`, `example_scripts/` — including
`data_gen_demos.sh`, the script behind P2).

This reverses the editorial direction of ADR 0005, which deliberately folded
the paradigm-convention docs *into* program.md. The distinction that
justifies the asymmetry: paradigm docs (§12) **are** consumed by in-loop
agents and the round5b LLM as part of the reproducible spec; launch
prerequisites are not.

## Decision

Move the P1–P7 runbook out of `program.md §8` into
`resource/logistics/prerequisites.md`.

- `program.md §8` becomes a one-line index that still **names all seven
  P-items**, so existing in-file cross-references (`§8 P1` at the §2
  determinism floor, `§8 P3` at §3 contamination, `§8 P7` at §6 crons,
  `§8 prereq P2` at §12.3, `per §8` at §12.7) continue to resolve.
- The detailed procedures (bash commands, the SQL prune pattern, the
  halt-R5 branch, config-copy specifics) live in
  `resource/logistics/prerequisites.md`.
- The "no required ordering, but run P3 before the expensive P2" sequencing
  note is recorded in the logistics file (P3 is the only prerequisite with a
  halt-R5 outcome — ADR 0010 — so it should gate before compute is spent on
  demo collection).

## Consequences

- ✅ `program.md` reads cleanly as the in-loop + round5b-reproducible spec;
  one-off orchestrator chores no longer dilute it.
- ✅ Aligns with §11's stated home for operational detail; co-locates P1–P7
  with the example scripts that implement them.
- ✅ All §8 cross-references survive because the stub keeps the P-item names.
- ✅ The P3 halt-branch and the "run P3 before P2" risk-sequencing guidance
  are now captured explicitly rather than implied.
- ❌ One added cross-file hop: full procedures are a click away from §8
  rather than inline. Mitigated by the stub naming every P-item with a
  one-line summary.
- ❌ Reverses ADR 0005's consolidation direction for one section. Recorded
  here with the consumed-by-the-spec vs orchestrator-chore distinction so
  the asymmetry is intentional and auditable, not drift.

## Alternatives considered

- **Keep in program.md, reframe the §8 heading:** rejected — relabeling does
  not fix the category mismatch (setup work inside the in-loop/round5b spec)
  and leaves the runbook out of its §11-designated home.
- **Move with no ADR:** rejected — silently reversing ADR 0005's direction
  would read as drift; the distinction is worth one ADR.
- **Put the runbook in an ADR / the launch checklist in `state/`:** rejected
  — ADRs record decisions, not runnable runbooks; `state/` is dynamic runtime
  state, not static setup procedure.

## Open

None.

## Update (2026-05-31): renumbered P1–P7 → C/G

After this ADR, the prerequisites were split into **Corrective** (one-off
setup-mistake fixes, retired once done) and **Launch gates** (verify/decide/
operational, kept until launch), and the flat `P1–P7` IDs were renumbered to
kind-prefixed IDs. The references to old P-numbers in this ADR's Decision
section above, and in ADRs 0004 (`P5`), 0007 (`P1-P6`), 0010 (`P3`), and
`project.yaml` (`P7`), should be read through this map (canonical copy lives in
`resource/logistics/prerequisites.md`):

| old | new | task | kind |
|---|---|---|---|
| P1 | G1 | eval determinism check | gate |
| P2 | C1 | re-collect V5 demos | corrective |
| P3 | G2 | kkanbu graph inspect/clean | gate |
| P4 | C2 | action-history unit test | corrective |
| P5 | C3 | V5 eval configs (retired) | corrective |
| P6 | G3 | validate program.md | gate |
| P7 | G4 | launch crons | gate |

The ADR bodies above are left as written (historical record); this map is the
resolver.
