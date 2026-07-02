# Summary so far — Stream `offline_rl`, Batch 1

## Current state relevant to this stream

The `offline_rl` paradigm anchor is the batch-0 IQL recipe
(`experiment_cards/offline_rl/batch_0/B0.json`), re-anchored 2026-06-27 in
`state/anchors/offline_rl.json`. The benchmark is the **weighted composite**
(program.md §2; weighted across the six densities, never a plain mean):

- **composite_weighted = 62.98**, 95% CI **[60.44, 65.94]**, 3 seeds
  (seeds 1/7/42), `single_seed=false`, `provisional=false`, `obs_dim=75`,
  k=0.
- Per-density success (mean): 0.01->98.7 | 0.02->97.7 | 0.04->92.7 |
  0.08->67.3 | 0.12->44.7 | 0.16->35.0.
- Any batch-1 claim landing inside [60.44, 65.94] is within seed noise and is
  **not** a meaningful improvement; a real win must clear the CI upper, 65.94.

(Note: the B0 card's `5_actual_result` quotes composite ~= 72.4 from the
training-cluster eval; the re-anchored, det-flagged 3-seed evaluator value of
**62.98** is the canonical benchmark per `state/anchors/offline_rl.json`.)

**Dominant failure mechanism.** No batch-1 cards or mechanism-analyzer parts 6/7
exist yet for this stream (`experiment_cards/offline_rl/` holds only
`batch_0/B0.json`, whose `6_analysis = null`). The structural signal is the
density cliff: success is near-ceiling at low density (>=97% @ <=0.02) and
collapses with obstacle density (44.7% @ 0.12, 35.0% @ 0.16). Composite weight
concentrates on that tail (weights 2.0 / 2.5 @ 0.12 / 0.16), so the marginal
value of any modification is dominated by cluttered-scene behavior. The R4
lesson carried into program.md §12.3 is that **expert-only demos cap what
offline RL learns beyond BC**; B0 already partially addresses this with a
*mixed-quality* dataset (`astar_traj_frac_f21.hdf5`, 21% failures), which is
what lets IQL's value function exploit negative examples.

**Critical batch-1 constraint (program.md §12.3 "Core-MLP deviation").** The B0
anchor used a `LIDARAttentionGaussianActor` with actor/critic width `[256,256]` +
attention -- NOT the mandatory `(512,256,128)` core MLP (§5/§12.8). Any batch-1
slot MUST port the policy onto the standard `(512,256,128)` core; attention is
permitted only as an *auxiliary* module around that core. So a batch-1 win has to
clear 65.94 *while also* satisfying the core-MLP constraint -- the search must
surface mechanisms (not just a wider net) that recover/exceed the anchor under
the standard core.

**Action / algorithm constraints (program.md §12.3).**
- Action space is fixed at **3D body-frame velocity** `(v_x, v_y, v_yaw)` for all
  offline-RL algorithms; none output trajectories.
- Wired trainers: **IQL, CQL** (`base_offline_rl_trainer.py`). **TD3+BC has
  networks but no trainer**; AWR/AWAC are not implemented -- a slot proposing them
  must include the trainer wire-up (and is subject to the SLURM-ALGO cap).
- IQL defaults `expectile=0.7`, `temperature=3.0`; CQL `cql_alpha=1.0`.
- `action_history_len` k in {0,1,2,3} is a permitted knob (datasets sliced from
  the k=3 / 75D bundle); B0 is k=0.

## Relevant prior websearch reports

None. This is batch 1; `websearches/offline_rl/` contains no `batch_0/report.md`.

## Known open questions

1. Which offline-RL mechanism most reliably lifts the **high-density** tail
   (0.12 / 0.16) where composite weight concentrates, under a `(512,256,128)`
   core?
2. Does porting from the `[256,256]`+attention actor onto the standard core MLP
   cost or gain composite, and does an attention block as an *auxiliary* module
   around the core recover any loss?
3. Mixed-quality / data-augmentation: is the f21 (21%-failure) mix near-optimal,
   or do offline-RL methods benefit from a different success/failure ratio or
   explicit failure-aware / return-based reweighting?
4. Hybrid **offline->online** fine-tuning (program.md §12.3 explicitly suggests it
   when pure offline plateaus): which recipes (Cal-QL, RLPD, off2on, IQL->online)
   transfer cleanly to a fixed-distribution, LIDAR-only navigation task?
5. Do the PPO/BC failure modes (e.g. goal-pursuit-bias-under-conflict) appear in
   value-aware IQL/CQL policies, or does the value function suppress them?
