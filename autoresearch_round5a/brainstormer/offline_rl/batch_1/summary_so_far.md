# Summary So Far — Brainstormer, Stream `offline_rl`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/offline_rl/batch_1/report.md` (2 kkanbu iterations, 3 WebSearch calls; WebFetch unavailable so findings are summary-depth).
- **PRIMARY lever (kkanbu's steer):** milder conservatism targeting the OOD-density tail (0.12/0.16). Either MCQ-style mild pessimism (Lyu et al. 2022, NeurIPS — MCQ 72.8 vs IQL 59.9 on non-expert data; needs a trainer mod, SLURM-ALGO cap applies) or CQL with a tuned/reduced `cql_alpha` (already wired, `cql_alpha=1.0` default; architecture-neutral). The single-density-train → OOD-density-eval setup makes "generalization beyond support" the literal failure mode. [iteration_1.md Term 2; report §"For the brainstormer"]
- **SECONDARY / diagnostic lever:** return/trajectory reweighting of the f21 mixed dataset (Yue et al., "Harnessing Mixed Offline RL Datasets via Trajectory Weighting"). Algorithm-agnostic, drop-in for the existing IQL/CQL trainer, no architecture change. kkanbu wants it run AS A DIAGNOSTIC — instrument whether it moves the OOD tail vs merely the in-distribution mean. [iteration_1.md Term 1]
- **SET ASIDE for batch-1:** Cal-QL / offline→online (Nakamoto et al. 2023). Needs an online finetuning phase — out of scope for the fixed-distribution offline loop; breaks the clean single-density control. [iteration_1.md Term 3]
- **BEAT-BAR:** composite must clear the anchor CI upper (65.94), not just the 62.98 point estimate; weight is on 0.12/0.16, so report per-density tail, not just composite. [report §"For the brainstormer"]

## 2. Project conventions for this stream (program.md §12.3 + §5 + §12.8, verbatim)
- §12.3: "**Action space: 3D body-frame velocity `(v_x, v_y, v_yaw)` for *every* offline-RL algorithm** (IQL, CQL, TD3+BC) ... **None output a trajectory.**"
- §12.3: "Available algorithms with trainers wired: **IQL, CQL**. TD3+BC has actor/critic network components ... but no end-to-end trainer ... A brainstormer slot proposing TD3+BC / AWR / AWAC must include the trainer wire-up in its experiment scope (and is subject to the §4.6 SLURM-ALGO cap ...)."
- §12.3: "Default hyperparameters per implemented algorithm: IQL: `expectile = 0.7`, `temperature = 3.0`; CQL: `cql_alpha = 1.0`."
- §12.3 Core-MLP deviation: "the `offline_rl` B0 anchor was trained as a `LIDARAttentionGaussianActor` with actor/critic width `[256,256]` + attention, NOT the `(512,256,128)` core. ... The `(512,256,128)` core-MLP constraint (§5) remains **non-negotiable for every batch-1+ autoresearch experiment**; a batch-1+ `offline_rl` slot should bring the policy onto the standard core (the attention block may be treated as an auxiliary module around it)."
- §12.8: "Attention (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather than structural invariance." Auxiliary perception heads around the core are free.
- §5 immutable: "Network hidden sizes for the core policy MLP: `(512, 256, 128)`. Non-negotiable. Auxiliary modules around the core MLP may have their own dimensionalities."

## 3. Within-stream prior cards (R5)
- **offline_rl-B0** (`experiment_cards/offline_rl/batch_0/B0.json`, status: complete, human-seeded anchor):
  IQL, V5 75D obs, `action_history_dim=0` (fused 192), LIDAR-attention actor (`actor_hidden_sizes=[256,256]`, `critic/value_hidden_sizes=[256,256,256]`); A*-tied `path_following` reward (`proximity_scale=5.0`); stability fix (`log_std_min=-5` + policy grad-clip 1.0); dataset `data/imitation/astar_traj_frac_f21.hdf5` (21% failures, mixed-quality); expectile 0.7, temperature 3.0, lr 3e-4 cosine (warmup 1000, min_lr_ratio 0.01), batch 256, 600k steps (early-stopped ~200k), `steps_per_update=100`, `target_update_rate=0.005`, `discount=0.99`, `awr_clip_max=5.0`, `awr_max_weight=20.0`, `use_layer_norm=true`, `critic_weight_decay=1e-4`.
- **Anchor** (`state/anchors/offline_rl.json`, 3-SEED, seeds {1,7,42}, obs_dim 75/k0, NOT provisional): composite_weighted **62.98**, CI [60.44, **65.94**]. Per-density means: 0.01:98.7 | 0.02:97.7 | 0.04:92.7 | 0.08:67.3 | **0.12:44.7** | **0.16:35.0**. (The B0 card's own `5_actual_result` reports 72.4 from the original fast-tier eval; the re-anchor JSON re-eval'd the 18 offline cells on p100 → 62.98, ±~2pp cross-GPU non-determinism noted. The canonical number-to-beat is the state/anchors value: clear CI upper 65.94.)
- **§12.3 MANDATE for B0→B1:** B0's policy is on `[256,256]`+attention, NOT the `(512,256,128)` core. Batch-1 MUST port the policy onto the `(512,256,128)` core MLP (attention as an auxiliary module) and re-validate vs the anchor — the port itself may shift composite.

## 4. Cross-stream R5 cards relevant to this stream
None. Only batch-0 anchor cards exist in the other 10 streams (all `B0.json`); none of their `7_gap_and_future` fields reference offline_rl (grep-verified across `experiment_cards/*/batch_0/B0.json`).

## 5. Reopen candidates in this stream
None. No card in offline_rl (only B0, the anchor) carries `reopen_candidate: true` (grep-verified across `experiment_cards/`).

## 6. What is UNKNOWN (the questions kkanbu's proposal must address)
1. **Single-axis attribution under a mandated port.** §12.3 mandates porting the policy onto the `(512,256,128)` core (attention as auxiliary module). §4.5 wants a single-axis modification. The port is itself a structural change vs the B0 recipe. The open question: what is the ONE additional axis (if any) layered on top of the port — milder conservatism (CQL `cql_alpha` reduced, or MCQ), or dataset reweighting — and how is composite attributable when the core port is also in play? (Is the port the "axis," with everything else held at B0 IQL values? Or port + one objective change?)
2. **Which lever for the OOD tail.** CQL-with-tuned-`cql_alpha` (already wired, no trainer mod, but B0 is IQL — switching algorithm IQL→CQL is itself a large change) vs MCQ (trainer mod, SLURM-ALGO cap) vs reweighting-as-diagnostic on the IQL recipe. The websearch frames reweighting as a *diagnostic*, not the primary improvement lever — does kkanbu want the slot to BE the milder-conservatism experiment, with reweighting deferred?
3. **Beating the bar at the tail.** Anchor tail is 0.12:44.7 / 0.16:35.0. To clear composite CI upper 65.94 with weights [2.0, 2.5] on those densities, the tail must move materially. What Δ at 0.12/0.16 does kkanbu expect, and what is the falsification clause?
4. **Action-history k.** B0 used k=0 (action_history_dim=0). §5 default is k=1. Does the port hold k=0 (to preserve attribution to the core-port axis) or move to k=1?
