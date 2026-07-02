# Agent handoff convention

Per-experiment context that doesn't belong in the card's structured fields (JSON) but should survive between pipeline stages lives in the worktree's `notes/` directory as `handoff_*.md` files. Every subagent in the per-experiment pipeline reads them at start and writes one before returning.

---

## 1. Why handoffs

The experiment card has structured fields (parts 1-7, `debug_notes[]`, `build_notes[]`, `review_notes[]`, etc.). Those capture the formal record. But pipeline stages often need to pass **informal context** to the next stage — gotchas, assumptions, things that looked off, working hypotheses, or "here's what I'd try next." Handoff files are where that free-form continuity lives.

Without this channel, agents would either silently lose context between stages or smuggle free text into structured fields.

---

## 2. Where they live

Inside each experiment worktree at:

```
${ROUND_ROOT}/worktrees/{stream}/B{N}-E1/notes/
```

Worktree-local only. These files are never copied to the main tree.

---

## 3. File naming

| Agent | File | When |
|---|---|---|
| `experiment-starter` | `handoff_experiment_starter.md` | Always (on every card's first build) |
| `experiment-builder` | `handoff_experiment_builder.md` | Always; overwritten if builder re-runs after a debugger or reviewer fix |
| `code-reviewer` | `handoff_code_reviewer.md` | Always (one verdict per reviewer invocation, overwritten on re-review) |
| `experiment-debugger` | `handoff_experiment_debugger_{n}.md` | `n` is the **next unused integer** — glob to find highest existing, then +1. Each attempt writes its own file; prior files are immutable. |
| `experiment-initial-analyzer` | `handoff_experiment_initial_analyzer.md` | Always (after card part 5 populated) |
| `experiment-mechanism-analyzer` | `handoff_experiment_mechanism_analyzer.md` | Terminal; nobody reads after |

Overwrite rule: all handoff files may be overwritten by their author on re-entry EXCEPT `handoff_experiment_debugger_{n}.md` — those are numbered and immutable (each debug attempt creates a new numbered file).

---

## 4. Reading rule (every pipeline agent)

At the start of its run, before doing anything else in the worktree:

1. `Glob` `<worktree>/notes/handoff_*.md`
2. `Read` every matched file
3. Keep the content in memory for the duration of the run

Order doesn't matter; the filenames make authorship and sequence clear.

---

## 5. Writing rule (every pipeline agent)

Before returning to the orchestrator, write exactly ONE file — the one named after this agent, per the table in §3. The write is the last worktree operation before the pre-return checklist.

Content template (not enforced — use what's useful):

```markdown
# Handoff from <agent_name> — <ISO-8601 UTC>

**For**: <intended next agent(s)>
**Experiment**: {stream}-B{N}

## What I did
- <1-3 short bullets>

## What to watch for
- <things the next agent should know: gotchas, assumptions, patterns, anomalies, working hypotheses>

## Suggested next steps (applicable mainly to debugger / reviewer)
- <what to try next if relevant>
```

---

## 6. Relationship to structured card fields

Handoff files do NOT replace structured fields. They complement them.

| Channel | Purpose |
|---|---|
| Card parts 1-4 (from brainstormer via starter) | Locked design intent |
| Card part 5 (initial-analyzer) | Structured result summary |
| Card part 6 (mechanism-analyzer) | Structured deeper analysis |
| Card part 7 (mechanism-analyzer register turn) | Structured gap + future direction |
| Card `debug_notes[]` | Structured machine-readable debug log |
| Card `build_notes[]` | Structured build log |
| Card `review_notes[]` | Structured code-reviewer verdicts |
| Card `advisor_consults[]` | Pointers to `advisor_decisions/` JSONs |
| Handoff files (`notes/handoff_*.md`) | Free-form between-the-lines context |

If something can be captured structurally, it belongs in the card. If it's the kind of thing a next-stage agent would say "I wish I knew that before I started," it belongs in the handoff.

---

## 7. Hygiene

- **No secrets.** No credentials, no tokens in handoffs.
- **No paths into other experiments.** Handoffs are per-worktree.
- **Keep them short.** A handoff is a note, not a report. If it's growing beyond ~200 words, most of it probably belongs in the card.
- **Append-only for numbered debugger files.** Never edit `handoff_experiment_debugger_1.md` from attempt 2 onward.
- **Never delete a handoff file.** If content is outdated, the next agent can note that; we keep the history.
