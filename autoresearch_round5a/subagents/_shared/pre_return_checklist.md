# Pre-return checklist template

Every subagent has a "Pre-return checklist (MANDATORY)" section before the return format. This partial defines the SHAPE; each subagent fills in its own items.

## Universal rule

**Verify each item by reading files back with `Read` / `Glob` / `Bash`. Do NOT trust your memory.**

The whole point of the checklist is to catch silent failures (a write that didn't happen, a state file that wasn't updated, a kkanbu call that wasn't actually made). Memory says yes; the filesystem says no. Trust the filesystem.

## Skeleton

```markdown
## {N}. Pre-return checklist (MANDATORY)

Verify each item by reading files back with `Read` / `Glob` / `Bash`.
Do NOT trust your memory.

**Structural**
- [ ] {file/path expectations specific to this subagent}

**Content**
- [ ] {content invariants specific to this subagent}

**kkanbu integrity** (if this subagent calls kkanbu — see _shared/kkanbu_discipline.md §6)
- [ ] Every `mcp__kkanbu__kkanbu_answer` call passed `learn=False`
- [ ] `session_id` reused across all calls in this invocation
- [ ] Active profile = ${KKANBU_PROFILE}

**Card integrity** (if this subagent edits the card — see _shared/card_update.md)
- [ ] Only allowlisted fields written for this subagent
- [ ] Locked fields (parts 1-4, id, stream, batch, expected_falsification) verified unchanged by spot-reading specific strings

**Honesty**
- [ ] No fabricated outputs; all claims traceable to read files
- [ ] If a tool was unreachable, noted explicitly

If any item fails:
1. Per ADR 0007: write `state/blocked.md` with the failure reason and auto-skip
2. Return `FAILURE` status
3. Do NOT silently continue
```

## What "Structural" and "Content" mean

- **Structural**: files exist at the right paths, directories created, branches exist, git is clean, JSON parses.
- **Content**: the actual contents satisfy the spec — e.g., a card's `5_actual_result` is non-null and contains the expected sections, a handoff has all required headings, a slot proposal has all 5 required fields.

## What "Honesty" catches

The hardest class of failure: the subagent thinks it did the work, but didn't. Common patterns:
- Claimed to run a smoke test but didn't (no scratchpad file, no command record)
- Claimed kkanbu's verbatim response but paraphrased it
- Claimed a checklist item passed without actually verifying
- Claimed to register a tool but the file isn't in `tools/`

The honesty section is the meta-check: "if I had to defend each claim, could I cite the file/output that proves it?" If not, it's not done.
