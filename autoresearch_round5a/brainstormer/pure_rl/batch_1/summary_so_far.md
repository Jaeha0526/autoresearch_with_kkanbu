# Summary So Far — Brainstormer, Stream `pure_rl`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/pure_rl/batch_1/report.md` (+ iteration_1/2.md). kkanbu closed the websearch loop with an explicit steer:
- **PRIMARY = the invariance family.** A representation INVARIANT to the train-test shift provably reduces the train-test A-distance and tightens the OOD generalization bound (arXiv 2310.15020), WITHOUT re-importing density variety through the side door (which the no-curriculum rule forbids). Concretely: obstacle-PLACEMENT randomization at fixed δ=0.04 and/or LIDAR observation normalization (optionally obs-noise/dropout as an invariance regularizer). [report.md L20, L44-45]
- **STRONG SECONDARY = raise `entropy_cost`.** The anchor's `entropy_cost=0.000172` is unusually low; field evidence (arXiv 1904.08129 + entropy-regularization consensus) is that the PPO train-test generalization gap widens without entropy regularization. Cleanest one-knob A/B, but a coarser, not-density-specific instrument. [report.md L22, L46]
- **PARKED = Hi-QARL adversarial-obstacle robustness** (arXiv 2503.11467) — same hierarchical-quadruped setting, density held fixed (curriculum is over adversary rationality), but judged too multi-axis to isolate mechanistically this batch. [report.md L24, L47]
- **The entire scoring gap is OOD** (δ≥0.08): anchor per-density is 100/100/96/87/69/73, and the composite weights at δ∈{0.08,0.12,0.16} are 1.5/2.0/2.5. Any mutation must be argued for in terms of why it lifts those denser-field survivors. [report.md L48]

## 2. Project conventions for this stream (program.md §12.1, verbatim anchors)
- "Default training config: `src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/training_config.py`"
- "Reward weighting (from `pure_rl/training_config.py`): `collision = -10` ...; `fall = -50`, `goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`, `boundary = -0.5`; `velocity_smoothness = -1`: kkanbu-tunable knob (streams 1-2 and 10-11)"
- "Training steps: ~15M"
- "Critic: symmetric (sees same obs as actor — no privileged info)"
- "Action-history length: kkanbu-available knob `action_history_len ∈ {0,1,2,3}` (all streams; obs/network auto-adapt, no data regen). R5 default **k=1** (§5); may revert to k=3 if PPO jerkiness returns (§13.6)."

## 3. Within-stream prior cards (R5)
- **pure_rl-B0** (`experiment_cards/pure_rl/batch_0/B0.json`) — category: pure_rl / PPO V5 baseline; status: complete. Verdict: anchor seed. brax PPO, V5 75D obs (k=3), policy/value [512,256,128], non-curriculum training at δ=0.04, 1e9-step restore-continuation. Composite **83.0** (single_seed, provisional=False); per-density 100/100/96/87/69/73. parts 6/7 (analysis/gap) are null.
- B0 **`recipe`** block is populated (the §2-required structured recipe): `rl_config = {entropy_cost: 0.000172, learning_rate: 0.000846, discounting: 0.9908, gae_lambda: 0.9359, batch_size: 10240, unroll_length: 20, num_timesteps: 5e8}`; `hparam_path = data/navigation/pure_rl/75D/hparam_tuning/.../best_params.json`; `restore_checkpoint_path = .../Go1NavigationForestEnvV5_20260409_014959/.../000402739200`; `output_checkpoint = .../Go1NavigationForestEnvV5_20260409_075218/.../000298188800`. Provenance orchestrator-verified vs training_progress.json (2026-06-25). This is the recipe batch-1 must MUTATE (single-axis), per §4.5 — relative to these ACTUAL optuna+restore params, not the literal training_config.py defaults.
- Stream anchor: `state/anchors/pure_rl.json` — composite_weighted 83.0, single_seed=true, provisional=false, obs_dim=75, checkpoint as above. (Note: B0 card text says composite ≈87.5; the reconciled anchor JSON is 83.0 — the bar to beat is the anchor's **83.0**.)

## 4. Cross-stream R5 cards relevant to this stream
None. No other stream's batch-1 cards exist yet (batch_1 is the first non-seed batch, all streams parallel from t=0 per ADR 0012), and no batch-0 card from another stream has a part-7 that references pure_rl. (Light scan only per R5.)

## 5. Reopen candidates in this stream
None. B0 has `reopen_candidate: false`; no prior batch-1 exists.

## 6. What is UNKNOWN (the open questions kkanbu's proposal should address)
- **Which single axis** best lifts the OOD survivors (δ∈{0.08,0.12,0.16}) without violating the fixed-δ=0.04 no-curriculum constraint: obstacle-PLACEMENT randomization at fixed density, LIDAR observation normalization, observation noise/dropout, or the coarser raise-`entropy_cost`. kkanbu must pick ONE and justify.
- **Mechanistic isolability**: kkanbu stated it "won't accept any score gain as a real result until I can explain mechanistically why the denser-field survival improved." Which lever's mechanism is most isolable here?
- **Attribution discipline (§4.5 / anchor-provenance)**: the mutation must alter the ACTUAL B0 recipe (the optuna `rl_config` / training scheme), not the literal config-file defaults. If kkanbu picks placement-randomization or obs-normalization, what concrete recipe field changes, and is it single-axis?
- **Curriculum boundary (§5)**: is "obstacle-PLACEMENT randomization at fixed δ=0.04" genuinely curriculum-free? Placement varies per-episode already in the env; the question is whether kkanbu's proposed knob holds the *training distribution* (δ, room, obstacle params, reward, goal) fixed across training steps. This is the key immutables self-check item.
- **Magnitude**: by how much should the chosen metric move vs the 83.0 anchor, and at which densities, to count as interesting?
