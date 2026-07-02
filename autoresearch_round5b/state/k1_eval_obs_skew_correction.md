# k=1 (69D) eval obs-skew — affects the eval_forest_student.py PIL path

> **SUPERSEDED (2026-06-27): the loop no longer evaluates via `eval_forest_student.py`.**
> All eval now goes through `main.py evaluate <stream config> --checkpoint <ckpt>` →
> `evaluator.py`, which AUTO-DERIVES the env `action_history_len` from the checkpoint's obs
> width (66+3k) and fails loud on an obs-contract mismatch — so there is **no `--obs-mask`
> juggling and no hand-set `action_history_len`**. The `--obs-mask` fix below applies ONLY to
> the now-deprecated standalone `eval_forest_student.py`; future slots do NOT need it. Kept for
> historical context.

> Raised by cr_pil_trajectory (FAIL on pil_trajectory-B1) 2026-06-24, confirmed by the
> orchestrator against eval_forest_student.py. Any k=1 BC/control stream evaluated via
> `eval_forest_student.py` MUST apply the fix below.

## The bug (SILENT corruption — no shape error)
k=1 students train on the PRE-SLICED 69D dataset (h1_clean*), where `slice_obs_to_hist1.py`
puts the **newest** action at obs[66:69] (= V5 obs[72:75]). But `eval_forest_student.py`
hardcodes `default_config()` → `action_history_len=3` → the env emits **75D** with the action
block **oldest-first** (obs[66:69]=a_{t-3}, obs[72:75]=a_{t-1}). The eval applies an obs mask
ONLY if given via `--obs-mask` or persisted in the checkpoint's `best_info['obs_mask']`; the
BC trainers wrote `obs_mask=None` (data was pre-sliced). With no mask, the raw 75D obs is fed and
`LIDARAttentionFeatureExtractor` slices `obs[:,66:69]` = the **OLDEST** action (and ignores
obs[69:75]). No shape error → the job runs to completion and emits plausible-but-silently-wrong
numbers, skewed on the exact copycat-relevant feature. Invalidates the comparison.

## The fix (apply to 02_eval.sh, all arms) — TWO PARTS, both required
1. Add `--obs-mask 0:66,72:75` to the `eval_forest_student.py` invocation → indices
   [0..65,72,73,74], putting the newest action at obs 66:69 to match training.
2. **REQUIRED companion fix (else the flag CRASHES):** `parse_obs_mask(obs_mask)` in
   eval_forest_student.py defaults to `obs_dim=70` and raises `ValueError` on index 74. Change that
   single CLI parse call to `parse_obs_mask(obs_mask, obs_dim=75)` (V5 native width). Verified
   empirically by pil_trajectory rebuild 264f3dd6a9. NOTE: each worktree has its OWN copy of
   eval_forest_student.py — the fix must be applied per-worktree.

(Alternatives to part 1: set the eval env `action_history_len=1` so it emits 69D natively, or persist
`obs_mask=[0:66,72:75]` into best_info.json.) ALSO extend the build smoke test to push an actual
**75D env-shaped** obs (sentinel newest action at obs[72:75]) through mask + the loaded net (the
original smoke test used a 69D synthetic obs, which is why it missed the skew).

## Affected vs safe (2026-06-24, batch 1)
- **AFFECTED** (eval_forest_student.py + pre-sliced 69D net + no --obs-mask):
  - pil_trajectory-B1 — code-review FAIL → re-build with fix.
  - pil_control-B1 — SAME bug; cr_pil_control missed it. Jobs 64543870-77 CANCELLED (were pending,
    zero waste) → re-build eval fix → re-review → re-submit.
- **SAFE**:
  - d06-B1 (value_distill_eval_config.py sets action_history_len=1 → env emits 69D natively).
  - privileged_rl-B1 (evaluation_config_b1.py, action_history_len=1).
  - d08-B1 (k=3/75D, eval_crdi.py action_history_len=3, trained on full v5_clean).
  - d09-B1 (k=3). pure_rl-B1 (k=3/75D). offline_rl-B1 / d07-B1 (action_history_dim=0, eval auto-detects fused 192).

## Why only the eval_forest_student.py path
The `main.py evaluate` path uses an eval config whose `action_history_len` can be set to 1 (env
emits 69D natively). `eval_forest_student.py` hardcodes `default_config()` (75D), so a k=1 net
there REQUIRES `--obs-mask`. Any future k=1 PIL-control/PIL-trajectory slot must add it.
