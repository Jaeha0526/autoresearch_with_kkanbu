# kkanbu call discipline

Every `mcp__kkanbu__kkanbu_answer` (and any other `mcp__kkanbu__*`) call from an autoresearch subagent MUST follow these rules. R5 mandate per program.md §6.

## 1. learn=False is mandatory

Every call passes `learn=False` explicitly:

```python
result = mcp__kkanbu__kkanbu_answer(
    question=<prompt>,
    learn=False,
    session_id=<see §2>,
)
```

Rationale: `learn=True` would let autoresearch artifacts contaminate kkanbu's identity model. The kkanbu profile (`${KKANBU_PROFILE}`, default `scientist` per ADR 0014) must represent the researcher's taste, not the loop's outputs.

## 2. session_id reuse within a single invocation

- **First call** in this subagent invocation: omit `session_id`; capture `session_id = result.session_id`.
- **Subsequent calls** in the SAME invocation: pass `session_id=session_id, learn=False`.
- **Across invocations** (different subagent calls): fresh `session_id` (do NOT persist across the subagent's return).

Example pattern:

```python
session_id = None
for k in range(MAX_ITERATIONS):
    if session_id is None:
        result = mcp__kkanbu__kkanbu_answer(question=prompt_k, learn=False)
        session_id = result.session_id
    else:
        result = mcp__kkanbu__kkanbu_answer(
            question=prompt_k,
            session_id=session_id,
            learn=False,
        )
    # ... process result ...
```

## 3. Profile verification before first call

Before the first kkanbu call in your invocation:

```python
who = mcp__kkanbu__kkanbu_of_who(action="list")
if who.active_user != "${KKANBU_PROFILE}":
    mcp__kkanbu__kkanbu_of_who(action="login", username="${KKANBU_PROFILE}")
```

## 4. Retry policy

If `mcp__kkanbu__kkanbu_answer` fails (timeout, transport error, kkanbu unreachable):

1. **Retry once** with a shortened prompt (drop the lowest-priority sections).
2. If the retry also fails: log `kkanbu unreachable` in your output (e.g., iteration_{k}.md or handoff), STOP the loop, do NOT continue with stale data.
3. Per ADR 0007: write `state/blocked.md` with the failure, mark the slot `skipped` with `reopen_candidate: true`, and return SUCCESS (auto-skip per the autonomous loop policy).

## 5. What kkanbu sees

The kkanbu prompt should include:
- The factual situation (what's been observed, what cards exist, what the websearch found)
- The specific question (what decision kkanbu needs to make)
- The response schema (what fields kkanbu's answer must contain)

What kkanbu must NOT see:
- Cross-stream contamination (kkanbu for `pure_rl` shouldn't be shown other streams' findings unless the brainstormer explicitly surfaces them via the cross-stream prior-cards channel)
- Hints, leading framings, "I think you should ..." prefixes from the subagent

## 6. Pre-return checklist items (every kkanbu-calling subagent)

Add these to your pre-return checklist:

- [ ] Every `mcp__kkanbu__kkanbu_answer` call passed `learn=False`
- [ ] The same `session_id` was reused across all kkanbu calls in this invocation
- [ ] Active profile was `${KKANBU_PROFILE}` (verified before first call)
- [ ] If kkanbu was unreachable at any point: noted explicitly and loop stopped per §4
