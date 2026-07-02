# Summary So Far — Brainstormer, Stream `offline_rl`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/offline_rl/batch_1/report.md`.
- The mandated port from the B0 actor `[256,256]+attention` onto the immutable `(512,256,128)` core is likely an **upside, not a tax**: field consensus (Offline-AC-Scales, §12.3) is that the final offline policy benefits from a larger/wider net for precise value/action fitting; the anchor's `[256,256]` may be under-capacity. Keep LIDAR-attention as the aux feature extractor feeding the wide core, and **preserve `use_layer_norm=True`** — LayerNorm is the single most-cited stabilizer against OOD value extrapolation (DR3, RLPD).
- **Stay with IQL over CQL** for this OOD-density problem: weighted-imitation/AWR extraction generalizes to unseen states better than pessimism-based methods (GOAT); CQL over-conservatism suppresses the value generalization the high-density (0.08–0.16) tail needs.
- **Cheapest high-value knob: raise IQL expectile τ from 0.7 toward ~0.8–0.9** (temperature β is comparatively insensitive). Higher τ ⇒ more optimistic value target ⇒ stronger policy improvement signal, which is what the OOD eval-state bottleneck needs.
- Bottleneck is **policy generalization to OOD eval states, not value fitting**; the mixed-quality f21 dataset (21% failures) already aligns with the "demonstration diversity beats near-optimal quality" finding. Offline→online (RLPD/Cal-QL) is the sanctioned escape hatch but changes the paradigm surface — websearcher recommends it land as a d06/d07 hybrid, keeping batch-1 offline-only.

## 2. Project conventions for this stream (program.md §12.3, verbatim)
- "**Action space: 3D body-frame velocity `(v_x, v_y, v_yaw)` for *every* offline-RL algorithm** (IQL, CQL, TD3+BC) … **None output a trajectory.**"
- "Available algorithms with trainers wired: **IQL, CQL**. TD3+BC has actor/critic network components … but no end-to-end trainer … AWR/AWAC are not implemented. A brainstormer slot proposing TD3+BC / AWR / AWAC must include the trainer wire-up in its experiment scope (and is subject to the §4.6 SLURM-ALGO cap …)."
- "Default hyperparameters per implemented algorithm: IQL: `expectile = 0.7`, `temperature = 3.0`; CQL: `cql_alpha = 1.0`."
- "**Core-MLP deviation (batch-0 anchor only — known TODO):** the `offline_rl` B0 anchor was trained as a `LIDARAttentionGaussianActor` with actor/critic width `[256,256]` + attention, NOT the `(512,256,128)` core. … The `(512,256,128)` core-MLP constraint (§5) remains **non-negotiable for every batch-1+ autoresearch experiment**; a batch-1+ `offline_rl` slot should bring the policy onto the standard core (the attention block may be treated as an auxiliary module around it)."
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 … Datasets for any k ≤ 3 are **sliced from the canonical k=3 / 75D bundle (no re-collection)**."

## 3. Within-stream prior cards (R5)
- **offline_rl-B0** (`experiment_cards/offline_rl/batch_0/B0.json`) — category: offline_rl / IQL mixed-quality (A*-path_following). Status: complete (human-seeded anchor). Verdict: 3-seed FINAL anchor, composite **62.98 [60.44, 65.94]** (`state/anchors/offline_rl.json`; p100-tier; the B0 card's 72.4 is the fast-GPU tier). Per-density: 0.01:98.7 | 0.02:97.7 | 0.04:92.7 | 0.08:67.3 | 0.12:44.7 | 0.16:35.0 — OOD tail (0.08–0.16) is the bottleneck. Recipe block present and non-empty (no HARD STOP): IQL, V5 66D (action_history_dim=0), expectile 0.7, temperature 3.0, lr 3e-4 cosine, batch 256, 600k steps (early-stopped ~150k), path_following reward, dataset `data/imitation/astar_traj_frac_f21.hdf5` (21% failures), `LIDARAttentionGaussianActor` actor `[256,256]` + critic/value `[256,256,256]` + attention, `use_layer_norm=True`, `critic_weight_decay=1e-4`.
- B0 part-7 explicitly tasks batch-1 with the core-MLP port (the mandated modification).

## 4. Cross-stream R5 cards relevant to this stream
None — this is batch 1 and the streams run in parallel from t=0 (ADR 0012); no sibling part-7 currently attacks an offline_rl constraint.

## 5. Reopen candidates in this stream
None (no prior offline_rl batches beyond the human-seeded B0).

## 6. What is UNKNOWN
- Does porting the IQL policy from `[256,256]+attention` onto the wider `(512,256,128)` core (attention retained as aux) help, hurt, or wash on the OOD-density tail? The mandate forces the port; the open empirical question is whether the added actor capacity translates into composite gain or just noise around 62.98.
- Is the OOD-tail bottleneck (0.08:67 / 0.12:45 / 0.16:35) movable by a more optimistic value target (expectile 0.7 → 0.8) without destabilizing the in-distribution densities (0.01–0.04 already ~93–99%)?
- Confound risk: the core port is mandatory, so there is no "core baseline" to isolate it against — the only freely-chosen lever this slot adds is expectile. Keeping every other knob identical to B0 maximizes attributability of (capacity + value-optimism) vs the [256,256] anchor.
