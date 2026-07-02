# Summary So Far — Brainstormer, Stream `d11`, Batch 1

Stream class: **tuning** (`tuning_within_constraint`). Batch-1 tunes a fixed
baseline paradigm assigned upfront; `anchor_reference` = that paradigm's batch-0
card; bar = that paradigm's batch-0 anchor JSON (per §4.5, §12.7, ADR 0009).

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d11/batch_1/report.md` (2 iterations, 3 WebSearch calls; WebFetch unavailable).
- kkanbu (in the websearch session) assigned **target paradigm = `pure_rl` (PPO)**, anchor composite **83.00** single-seed (`state/anchors/pure_rl.json`), and picked the **PPO entropy coefficient** as the batch-1 single-knob lever — RAISE it (more entropy regularization) from the baseline. (websearch §"For the brainstormer")
- Mechanistic tie: EPO / entropy-regularization evidence links the entropy term to **variance/oscillation reduction** under OOD shift — aligned with pure_rl's anomalous non-monotonic density curve (d0.16=73 > d0.12=69). [cite arxiv 2509.22576v2] (websearch iter_1 Term 1)
- Held for later slots (do NOT confound batch-1): entropy **schedule/adaptive** coeff; L2 weight decay ~1e-4; LR warmup / flat-minima schedule. Dropout excluded (PPO premature-termination confound, Igl et al. 2019). (websearch §"For the brainstormer")
- Methodology caution recorded by kkanbu: treat batch-1 as an **isolation experiment**, denoise with multiple seeds — not a verdict that entropy is "the" answer (reinforces §2 determinism floor + §4.4 multi-seed).

### Factual conflict to surface (context for the brainstorm)
The d11 websearch's stated justification for picking `pure_rl` was: "Diverges from
d10's expected `privileged_rl` target — satisfies the broaden-coverage preference."
**That premise is incorrect.** The d10 batch-1 websearch
(`autoresearch_round5a/websearches/d10/batch_1/report.md`, §"For the brainstormer")
ALSO assigned **target = `pure_rl` (PPO)** with the **PPO entropy-coefficient
magnitude/annealing** as its primary single-knob lever. So d11-as-assigned would
duplicate d10's paradigm AND its primary lever. §5 + §12.7 explicitly permit d10
and d11 to share a target ("Streams 10 and 11 may share a target or diverge"), so
this is legal — but the orchestrator's standing preference is to **broaden tuning
coverage** by having d11 pick a DIFFERENT paradigm than d10. (d10's brainstormer
report is not yet committed — streams run in parallel, ADR 0012 — but the d10
websearch assignment is unambiguous.)

## 2. Project conventions for this stream (program.md §12.7, verbatim)
- "Per §5 'Tuning defined by negation': 'No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair.'"
- "**Batch-1** tunes a **fixed baseline paradigm assigned upfront** by the brainstormer (a runnable default config in `src/navigation`, e.g. `pure_rl/training_config.py` or the IQL CLI defaults) — so d10/d11 run in parallel from t=0 without waiting for any experiment (ADR 0012)."
- "**Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time ... Streams 10 and 11 may share a target or diverge."
- "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."

## 3. Within-stream prior cards (R5)
None. d11 has no batch_0 and no prior cards (`experiment_cards/d11/` is empty). No `state/anchors/d11.json`. This is the stream's first batch.

## 4. Cross-stream R5 cards relevant to this stream
- **d10 batch-1 websearch** (not a card yet): assigns the same `pure_rl`/PPO-entropy target — see §1 conflict note. Directly informs d11's target choice (overlap/broaden-coverage).
- **pure_rl-B0 anchor recipe** (`experiment_cards/pure_rl/batch_0/B0.json`): the REAL recipe the 83.00 anchor trained with — `rl_config = {entropy_cost: 0.000172, learning_rate: 0.000846, discounting: 0.9908, gae_lambda: 0.9359, batch_size: 10240, unroll_length: 20, num_timesteps: 5e8}`, optuna `best_params` + restore-continuation from `…20260409_014959/…/000402739200`. Note the real `entropy_cost ≈ 1.72e-4`, NOT the websearch's "~1e-3 control point" — per the anchor-provenance rule (§4.5) any A/B must mutate the REAL recipe, so the entropy raise is relative to 1.72e-4.

## 5. Reopen candidates in this stream
None (no prior d11 batches).

## 6. What is UNKNOWN
The single decision this brainstorm must resolve:
1. **Target paradigm**: confirm the websearch's `pure_rl`/PPO entropy pick, OR re-target to a DIFFERENT paradigm to broaden coverage vs d10 (which also took pure_rl/PPO-entropy). Both are legal under §5/§12.7. Available batch-0 anchors (all non-provisional, all numerically usable): privileged_rl=85.83, pure_rl=83.00, pil_control=78.72, pil_trajectory=63.39, offline_rl=62.98.
2. **Single-knob lever** for whichever paradigm is chosen, as a clean A/B mutating the REAL batch-0 recipe (not a pristine config), respecting tuning-by-negation (hyperparameters/schedules only; core MLP, env, δ=0.04, no-curriculum immutable).
3. **Direction + magnitude** of the mutation, and the `expected_falsification` clause (Δ on which composite/density vs the chosen anchor).
