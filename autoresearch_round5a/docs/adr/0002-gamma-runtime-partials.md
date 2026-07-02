# ADR 0002: γ runtime partials for shared subagent procedures

## Status

Accepted — 2026-05-28

## Context

Counting duplication across the subagent suite:

| Shared procedure | Subagents that need it | Lines duplicated |
|---|---|---|
| Read universal context (program.md, logistics.md, conventions) | 6 | ~50 |
| Write `handoff_*.md` memo + convention | 4 | ~40 |
| kkanbu call discipline (`learn=False`, session_id reuse) | 4 | ~60 |
| Update card mechanics fields with locked-parts enforcement | 4 | ~80 |
| Pre-return checklist with file-readback validation | 11 | ~275 |
| Status / Checklist passes / Blockers return format | 11 | ~165 |
| `state/blocked.md` writing convention | 11 | ~55 |
| GPU spec / H200 warning | 3 | ~15 |
| Env activation incantation | 3 | ~15 |

≈ **755 lines of duplicated content**. Drift risk grows over time; a fix in one subagent silently fails to propagate.

## Decision

Adopt mechanism **γ — runtime cross-reference to partials in `subagents/_shared/`**:

```
autoresearch_round5a/subagents/
├── _shared/
│   ├── universal_context.md
│   ├── handoff_convention.md     # moved from resource/logistics/
│   ├── kkanbu_discipline.md
│   ├── card_update.md
│   ├── return_format.md
│   ├── pre_return_checklist.md
│   └── env_activation.md
└── *.md                          # subagent definitions, hand-edited
```

Each subagent's §0 / §1a reads the relevant partials (same Read tool, same pattern as today's program.md reads). No build step, no template rendering, no skill invocations.

Partials live ALONGSIDE the subagent definitions (not under `resource/`) because they're prompt-engineering content, not domain references.

Subagent-specific interpretive elaborations (e.g., builder's "when the card implies a core neural network policy") either:
1. Migrate UP into program.md so every consumer sees the same authoritative text, OR
2. Stay inline if they're genuinely subagent-specific

(Q8 chose option 1 for fair-comparison immutables.)

## Consequences

- ✅ Single source of truth per convention
- ✅ ~700 lines of duplication eliminated
- ✅ Fix-in-one-place behavior — updating `kkanbu_discipline.md` affects every kkanbu-calling subagent automatically
- ✅ No build step, no new tooling
- ❌ Reviewers must read multiple files to understand a subagent's full prompt
- ❌ At runtime, each subagent makes a few extra Read tool calls at startup (~3 per subagent, negligible cost)
- ❌ The subagent's effective prompt grows past the `.md` file's content — surprising for new readers

## Alternatives considered

- **Jinja render step (β)**: rejected — adds tooling complexity; the runtime-read pattern already exists in subagents
- **Claude Code skills (α)**: rejected — skills are for capabilities, not conventions. Wrong abstraction. Would clutter the global skill listing with 7 internal-use entries.
- **Keep duplication**: rejected — ~700-line debt grows over time; drift is silent
