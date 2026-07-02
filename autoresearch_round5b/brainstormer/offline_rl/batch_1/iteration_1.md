# Iteration 1 — Stream `offline_rl`, Batch 1

## Design context considered
- **summary_so_far §6 unknowns**: does the mandated `[256,256]→(512,256,128)` actor port help/hurt/wash on the OOD tail; is the OOD bottleneck (0.08:67/0.12:45/0.16:35) movable by a more optimistic value target; confound risk since the core port is mandatory (no core-baseline to isolate against).
- **§12.3 anchors (verbatim in summary §2)**: 3D-velocity action only; only IQL & CQL trainers wired (TD3+BC/AWR/AWAC require a trainer wire-up + SLURM-ALGO cap exposure); core-MLP port is non-negotiable for batch-1+.
- **Immutables (§5)**: LIDAR-only, frozen loco, env V5 fixed, six-density eval fixed, ~10k data scale, core MLP `(512,256,128)`, no curriculum.
- **B0 recipe** (`experiment_cards/offline_rl/batch_0/B0.json` `recipe` block, non-empty): the exact thing to mutate. Anchor = `state/anchors/offline_rl.json` composite 62.98 [60.44, 65.94].
- **Code plumbing check**: `src/navigation/training/offline_rl/trainers/iql_trainer.py` exposes `actor_hidden_sizes` (default `(256,256)`) and `use_attention`; with `use_attention=True` the actor `fusion_hidden_sizes=self.actor_hidden_sizes` — so setting `actor_hidden_sizes=(512,256,128)` ports the policy fusion core to the immutable size while keeping `LIDARAttentionGaussianActor`'s attention as the aux LIDAR feature extractor. Buildable with config knobs only.

## Proposal reasoning
The mandate (§12.3 / B0 part-7) forces the actor core port, so the design question is which *additional* lever (if any) to pair with the forced port. I weighed:
- **CQL switch** — rejected: websearch (GOAT, DR3) argues pessimism-based conservatism suppresses exactly the OOD value generalization the high-density tail needs; IQL's AWR extraction generalizes better. CQL is the wrong direction for this bottleneck.
- **TD3+BC / AWR / AWAC** — rejected for batch-1: not wired (§12.3); would consume the slot on trainer plumbing + SLURM-ALGO-cap risk rather than testing a hypothesis.
- **Offline→online (RLPD/Cal-QL)** — rejected for batch-1: changes the paradigm surface; websearcher recommends it as a d06/d07 hybrid. Keep batch-1 offline-only.
- **Dataset swap / re-collection** — rejected: §5 fixes data scale and §12.3 mandates slice-only; the f21 mixed-quality dataset is what produced the anchor, so reusing it keeps the comparison attributable.
- **Expectile bump (0.7 → 0.8)** — accepted as the single paired lever: websearch's cheapest high-value knob; a more optimistic value target directly attacks the OOD-tail bottleneck. I picked 0.8 (not 0.9) as the moderate, well-supported end of the recommended 0.8–0.9 band to limit destabilization risk on the already-strong in-distribution densities.

Decision: **port the actor onto `(512,256,128)` (mandated) + raise IQL expectile 0.7→0.8 (hypothesis lever)**, holding every other B0 knob fixed (attention aux, LayerNorm on both nets, temperature 3.0, lr 3e-4 cosine, batch 256, 600k steps early-stop, path_following reward, f21 dataset, action_history_dim=0, critic_weight_decay=1e-4, critic/value `[256,256,256]`). Holding critic/value at B0 width (they are aux, not the core policy MLP) keeps the change set minimal and attributable: the two moving parts are actor capacity + value optimism, both pointed at the OOD tail.

## Proposal
- **Category**: offline_rl / IQL core-MLP port + value-optimism (expectile)
- **Motivation**: Discharge the non-negotiable §5/§12.3 core-MLP port (actor `[256,256]+attn` → `(512,256,128)`+attn aux) and pair it with the best-supported single OOD lever (expectile 0.7→0.8) to lift the high-density tail (0.08–0.16) that caps the 62.98 anchor.
- **Concrete config**: Mutate B0 `recipe` (algorithm `iql`, dataset `data/imitation/astar_traj_frac_f21.hdf5`, reward `path_following`, obs 66D / action_history_dim=0, lr 3e-4 cosine + 1000 warmup + min_lr_ratio 0.01, batch 256, discount 0.99, num_steps 600000 early-stop, steps_per_update 100, target_update_rate 0.005, temperature 3.0, awr_clip 0–5 / max_weight 20, use_layer_norm=True, use_attention=True, lidar_hidden_size 64, num_attention_heads 4, critic_weight_decay 1e-4, critic_hidden_sizes [256,256,256], value_hidden_sizes [256,256,256]) with exactly two changes: (1) **`actor_hidden_sizes: [256,256] → [512,256,128]`** (mandated core port; attention retained as aux); (2) **`expectile: 0.7 → 0.8`**. 1+2 seed staging (seed 1 then 2,3). Eval via `main.py evaluate` with the per-stream `Go1NavigationForestEnvV5/offline_rl/evaluation_config.py` (iql_mode), six-density sweep.
- **Expected outcome**: composite **rises above the anchor CI upper (65.94)**, target ≈ 66–70 (Δ ≈ +3 to +7 vs 62.98), gain concentrated in the up-weighted OOD densities 0.08/0.12/0.16; in-distribution 0.01–0.04 hold ≥ anchor. Mechanism: wider actor core fits the AWR-weighted action distribution more precisely, and τ=0.8 gives a more optimistic improvement signal on under-covered OOD states.
- **Expected falsification**: Hypothesis "porting IQL onto the `(512,256,128)` core + expectile 0.8 improves OOD generalization" is FALSIFIED if the 3-seed composite does not exceed the anchor CI upper (65.94), i.e. composite stays ≤ ~65.9 (no movement beyond seed/GPU noise above 62.98).
- **Anchor reference**: null (paradigm stream — scored against its own `state/anchors/offline_rl.json`, per ADR 0009).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Immutables self-check: pass — see below

## Immutables self-check (§4.5, 8 items, positive evidence)
1. **Perception LIDAR only**: obs is V5 66D (2 base + 64 LIDAR, action_history_dim=0); LIDAR-attention operates over the 64 LIDAR rays; no depth/camera/RGB — OK.
2. **Locomotion frozen**: offline RL trains only the navigation policy on a static dataset; the loco checkpoint is read-only via the hierarchical wrapper, no gradients into it — OK.
3. **Environment fundamentals fixed**: dataset is δ=0.04 V5 expert demos; physics/30×30 room/obstacle-gen untouched — OK.
4. **Evaluation pipeline fixed**: six-density sweep + fixed composite weighting via `offline_rl/evaluation_config.py` (iql_mode); only target density varies — OK.
5. **Training-data scale fixed**: reuse the existing ~10k-scale f21 mixed-quality dataset; no re-collection, no 10× scale-up (slice-only rule honored) — OK.
6. **Core MLP `(512,256,128)`**: this is the explicit fix — actor fusion core set to exactly `[512,256,128]`; attention is an aux feature extractor around it (critic/value are aux, not the core policy MLP) — OK.
7. **Env = `Go1NavigationForestEnvV5`**: eval + dataset are V5; no V3 — OK.
8. **No curriculum**: offline RL on a fixed static dataset (single δ=0.04 distribution, no density/reward-weight schedule across steps); lr cosine + warmup are optimization-side schedules, explicitly permitted — OK.

All 8 clear → proposal finalized.
