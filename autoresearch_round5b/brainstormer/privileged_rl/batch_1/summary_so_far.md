# Summary So Far — Brainstormer, Stream `privileged_rl`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/privileged_rl/batch_1/report.md` (3 iterations, 9 WebSearch calls).
- B0 already exploits the asymmetric-critic mechanism (aliasing-error removal); a win will NOT come from "adding" asymmetry — it must come from **what the critic conditions on**, or switching to a distillation variant (websearch §"For the brainstormer" pt 1).
- **Enrich the privileged critic input** is the cheap, theory-backed, immutable-safe lever: "Informed Asymmetric Actor-Critic" (arxiv 2509.26000) proves any state-conditioned privileged signal keeps the policy gradient unbiased. Actor stays LIDAR-only, core MLP untouched; add ground-truth nearest-obstacle geometry / clearance margins to `privileged_state`. Directly targets the δ=0.16 cliff (pt 2).
- The δ=0.16 collapse (64%, the 2.5x-weighted bin) is a state-coverage problem; curriculum / density-DR are banned. Legal levers: richer critic signal, entropy/exploration schedules (permitted, not curriculum), DAgger on-policy correction (pt 3).
- Distillation (teacher→LIDAR student) is a genuine alternative but risky: "To Distill or Decide?" (NeurIPS 2025, arxiv 2510.03207) shows distillation underperforms end-to-end when the optimal policy needs info-gathering actions — this forest has perceptual-symmetry/commitment dynamics. If used, must be DAgger not plain BC (pt 4).
- Guardrail: anchor is single-seed with degenerate CI; eval drift ±1.4pp unless determinism flags set. No sub-2pp delta is real signal; run full multi-seed; target the 0.12/0.16 bins (pt 5).

## 2. Project conventions for this stream
Verbatim from program.md §12.2 (`privileged_rl`):
- "Default training config: `src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`"
- "**Asymmetric actor-critic**: critic sees `privileged_state` (combined state + normalized waypoints); actor sees LIDAR + state only. There is no dedicated network file — the asymmetry is implemented env-side: the `strategy=\"privileged_rl\"` switch in `src/navigation/envs/go1_navigation_forest_env_v5.py` (search `privileged_state`) exposes the extra state in `info`, and the standard PPO trainer wires the critic to read it."
- "**Privileged-obs distillation**: privileged-obs teacher policy → LIDAR-only student via behavior cloning / DAgger. Pipeline lives in `src/navigation/imitation/bc_trainer/`."
- "Reward weighting inherited from `pure_rl` defaults unless the card overrides."
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 — RL, obs/network auto-adapt, no data regen. Default **k=1**; may revert to k=3 per §13.6. ... the batch-0 anchor may differ in obs dim from later experiments."

Verified in code (`go1_navigation_forest_env_v5.py:214`): `privileged_state = jp.concatenate([combined_state, info["normalized_waypoints"]])` — i.e. the critic's only privileged extra over the actor is the A* `normalized_waypoints`. It does NOT currently see ground-truth obstacle geometry, even though `info['obstacle_positions']` (padded to `max_obstacles=300`) is available in `_get_obs`.

## 3. Within-stream prior cards (R5)
- `privileged_rl-B0` (batch_0) — category: asymmetric PPO V5 baseline; status: complete. Recipe block present and non-empty (rl_config + hparam_path + restore_checkpoint_path + output_checkpoint), provenance orchestrator-verified — HARD-STOP cleared.
  - Recipe: brax PPO asymmetric critic, V5 75D (k=3), δ=0.04 no-curriculum, `num_timesteps=5e8`, `entropy_cost=0.0112`, `learning_rate=5e-4`, `discounting=0.9951`, `gae_lambda=0.9542`, `batch_size=6400`, `unroll_length=25`; warm-started via `restore_checkpoint_path=.../000125798400`.
  - Result (anchor `state/anchors/privileged_rl.json`, weighted-only composite, reconciled 2026-06-25): **composite 85.83** (single_seed=True, provisional=False, all 6 densities). Per-density: 0.01:99 | 0.02:100 | 0.04:99 | 0.08:91 | 0.12:89 | **0.16:64**.
  - parts 6/7 (analysis, gap_future): null (batch-0 seed card).
- Anchor at `state/anchors/privileged_rl.json`: composite 85.83, NOT provisional → a valid numeric threshold for this stream's own batch judgment.

## 4. Cross-stream R5 cards relevant to this stream
None. No other-stream batch-1 cards with part-7 references to privileged_rl exist yet (streams run in parallel from t=0, ADR 0012; this is batch 1).

## 5. Reopen candidates in this stream
None (no prior batch in this stream beyond the human-seeded B0, which carries `reopen_candidate: false`).

## 6. What is UNKNOWN
- **The dominant open question:** the composite (85.83) is dominated by the δ=0.16 cliff (64%, weight 2.5). B0's critic privilege is ONLY the A* waypoints — it never sees the true obstacle field, so at high density its value/advantage estimates are computed off the heavily-aliased LIDAR `combined_state`. Does giving the critic *unaliased ground-truth local obstacle geometry* (nearest-K relative positions + signed clearance) tighten advantage estimation enough at δ=0.12/0.16 to lift the policy there, while the deployed actor stays strictly LIDAR-only?
- Is the high-density failure a value-estimation problem (critic-fixable) or an actor-capacity / partial-observability problem (critic-unfixable, would need distillation or richer LIDAR)? The Informed-Asymmetric-AC theory predicts the former is at least partly addressable; this experiment is the discriminating test.
- How much of the +Δ, if any, survives multi-seed + determinism flags given the ±1.4pp eval drift and single-seed anchor?
