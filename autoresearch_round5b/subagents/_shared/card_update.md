# Experiment card update rules

## Locked fields (NEVER write)

These are set by `experiment-starter` from the brainstormer's verbatim output and are immutable for the rest of the pipeline:

- `id`, `stream`, `batch`, `category`, `created_utc`, `worktree_path`, `source_iteration`, `reopened_from`
- Parts 1–4: `1_id_category`, `2_motivation`, `3_description`, `4_expected_result`
- `expected_falsification`
- `anchor_reference` (per ADR 0009 — fixed at slot-design time, never re-picked mid-slot)

If your subagent thinks one of these needs to change, that's a design-intent change, not a mechanics change. Write `state/blocked.md` with the reason and auto-skip per the autonomous loop policy (ADR 0007).

## Subagent-specific writable fields

| Subagent | Allowed to write |
|---|---|
| `experiment-starter` | All locked fields (initial population) + `status="drafted"` or `status="skipped"`, `skipped_reason`, scaffold all mechanics fields as empty |
| `experiment-builder` | `status="built"`, `scripts_path`, `output_paths`, `build_commit`, `build_notes[]` |
| `code-reviewer` | `status="reviewed_pass"` \| `"reviewed_suggest"` \| `"reviewed_fail"`, `review_notes[]` (append) |
| `experiment-debugger` | `debug_notes[]` (append), `job_ids` (append), `status="running"`/`"skipped"`, `reopen_candidate` |
| `experiment-initial-analyzer` | `5_actual_result`, `status="analyzing"` |
| `experiment-mechanism-analyzer` | `6_analysis`, `7_gap_and_future`, `reanalysis_progress`, `status="complete"` |

## Card update procedure

1. `Read` the card from `${ROUND_ROOT}/experiment_cards/{stream}/batch_{N}/B{N}.json`.
2. Apply the change in memory (preserve all other fields verbatim, byte-for-byte).
3. `Write` the full updated JSON back to the same path.
4. Re-read with `Read` to verify your write succeeded and the locked fields are unchanged.

**Never** use `sed` / `awk` / partial bash edits on the card. JSON is structured; always parse-and-rewrite via the Write tool.

## Common mistake to avoid

The card lives in the main tree (`${ROUND_ROOT}/experiment_cards/...`), NOT in the worktree. This is the only main-tree file your subagent edits (alongside `state/blocked.md` on fatal failure). Do not confuse it with the worktree's `notes/` handoff files.
