# notes/

Scratchpad and agent handoff folder for this experiment worktree.

## Agent handoff files (`handoff_*.md`)

Every pipeline subagent (experiment-starter, -builder, -debugger,
-initial-analyzer, -reanalyzer) reads all `handoff_*.md` here at
start and writes one of its own before returning. Naming:

| Agent | File |
|---|---|
| experiment-starter | `handoff_experiment_starter.md` |
| experiment-builder | `handoff_experiment_builder.md` |
| experiment-debugger (attempt n) | `handoff_experiment_debugger_{n}.md` |
| experiment-initial-analyzer | `handoff_experiment_initial_analyzer.md` |
| experiment-reanalyzer | `handoff_experiment_reanalyzer.md` |

Debugger files are **numbered and immutable** (each attempt writes a
new one; prior files are never edited). All other files are
overwritten by their author on re-entry.

Full convention:
`<repo-root>/autoresearch_round2/resource/logistics/handoff_convention.md`

## Other uses

Free scratchpad. Write anything temporary here — config drafts,
planning notes, debugging jottings. Worktree-local only; never copied
back to the main tree. For durable content, write to
`<repo-root>/autoresearch_round2/...`.
