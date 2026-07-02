# Brainstormer Report — Stream `offline_rl`, Batch 3

**Stream**: offline_rl
**Batch**: 3
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none flagged on B1/B2)

## Slot
- **Category**: offline_rl / critic-side value-bounding stabilization (OFN + critic gradient
  clipping) to fix the IQL bootstrap divergence, then a fair re-test of the k=1 anti-freeze lever.

- **Motivation**: B2's 3-turn mechanism analysis pinned the universal offline_rl failure to a
  CRITIC/VALUE BOOTSTRAP DIVERGENCE — q_mean->254, |q|max 441, 4 post-warmup sign-flips,
  val_q_loss spike 1074, present across ALL B1 seeds and B2. Both prior batches mis-targeted
  the already-most-protected ACTOR (which has dropout, wd, and grad-clip 1.0) while the CRITIC
  (LR 3e-4 unchanged, NO grad-clip, NO effective normalization) is the net that actually
  diverges. Consequence: the k=1 anti-freeze lever was NEVER fairly tested — both batches
  measured a diverged actor dragged along by a diverged critic. The batch-3 websearch ranks a
  critic-feature VALUE-BOUNDING normalization (Hussing 2024 Output Feature Normalization /
  SEEM / DR3 family) as the #1, highest-mechanism-fit remedy for exactly this self-excitation
  signature, with critic gradient clipping as the cheapest aligned co-lever (the policy already
  clips at 1.0; the critic clips at nothing). Fix the critic, gate convergence, finally read k=1
  against the 62.98 anchor.

- **Concrete config**: Mutate the B0 recipe (`experiment_cards/offline_rl/batch_0/B0.json`):
  1. **[HEADLINE] Critic value-bounding fix** — (a) add **OFN** (unit-sphere normalization
     `x/(||x|| + eps)`) to the fusion output of `LIDARAttentionQNetwork` (both Q heads) and
     `LIDARAttentionValueNetwork`, immediately before the final `Dense(1)`
     (`src/navigation/networks/critic_networks.py`); (b) add `optax.clip_by_global_norm(1.0)` to
     the Q and V optimizers in `iql_trainer.py` (lines 239-244 and the schedule-rebuild path
     286-294), mirroring the existing `policy_optimizer` clip. Both are critic-only "bound the
     bootstrap" changes; neither touches the actor or policy core.
  2. **Actor reverted to the B0/anchor baseline** — drop B2's actor stabilizers (dropout 0.1,
     actor wd 1e-4, actor LR 1e-4); actor LR back to 3e-4, no dropout. B2 proved they were
     counterproductive (slowed BC fit, removed the lucky convergence checkpoint, added a fall
     mode). This is a reversion-to-anchor, not a new hypothesis.
  3. **Standing deltas held** — (512,256,128) actor core (mandated S5/S12.3 port, `use_attention=True`
     aux); **k=1** via the verified 69D f21 slice `astar_traj_frac_f21_h1.hdf5`
     (`concat(obs[:,:66], obs[:,72:75])`, reuse B2's file — no re-collection).
  4. **All else = B0/anchor**: IQL; expectile 0.7 (anchor value); temperature 3.0; lr 3e-4
     cosine /1000 warmup/min_lr 0.01; batch 256; discount 0.99; target_update_rate 0.005;
     awr_clip 0-5/max 20; critic_wd 1e-4; critic/value `[256,256,256]`+attention; reward
     path_following (proximity 5.0, waypoint 0, velocity_dt 0.5); train delta=0.04.
  - **Eval**: `main.py evaluate` with `offline_rl/evaluation_config.py` (iql_mode), six-density
    sweep + fixed weights, k auto-derived from the 69D checkpoint. **1+2 seed staging.**
  - **Gate**: run `tools/iql_critic_bootstrap_divergence_probe.py` on seed_1 BEFORE reading any
    composite; only promote to seeds 2,3 if the critic converges.

- **Expected outcome**:
  - **PRIMARY (convergence gate)**: the critic CONVERGES — q_mean bounded (no runaway, no
    post-warmup sign-flips), val_q_loss bounded (no >1000 spike), and the actor saves a real
    `best` checkpoint (`best_step > 0`, beat_init=True) — versus B1/B2's universal divergence
    (`best_step=0`, q_mean->254, val_q_loss 1074).
  - **SECONDARY (conditional on convergence)**: with a stable advantage (`Q-V`) signal, k=1's
    temporal cue reduces the open-space freeze/yaw-flip at the up-weighted OOD tail
    (0.08/0.12/0.16); target 3-seed composite > anchor CI upper 65.94 (Delta ~ +3..+6 vs 62.98),
    ID densities (0.01-0.04) holding at/above anchor.

- **Expected falsification**: Hypothesis "a critic-side value-bounding fix (OFN + critic
  gradient clipping) stops the IQL bootstrap divergence and lets k=1 beat the offline_rl
  anchor" is FALSIFIED in two stages: **(PRIMARY GATE)** it is falsified as a convergence remedy
  if seed_1's critic still diverges per `iql_critic_bootstrap_divergence_probe.py` (q_mean
  unbounded / >=1 post-warmup sign-flip / val_q_loss spike / `best_step == 0`); **(SECONDARY,
  only if the critic converges)** the k=1 anti-freeze claim is FALSIFIED if the 3-seed mean
  composite does not exceed the anchor CI upper 65.94 — in which case the converged-but-flat
  result attributes the OOD ceiling to the expert-data coverage gap (route next batch to
  slice-only augmentation), not to memorylessness.

- **Immutables self-check**: pass — all 8 S5 immutables respected. The only architectural change
  (OFN) lands in the CRITIC/VALUE networks (`LIDARAttentionQNetwork`/`LIDARAttentionValueNetwork`),
  which S5 explicitly classes as "auxiliary modules around the core MLP [that] are free", and
  the B0 anchor itself ran a critic ([256,256,256]+attn) distinct from its actor ([256,256]) —
  the critic is an established separate, tunable component. The policy core (512,256,128) is
  byte-untouched; critic grad-clip is a permitted optimizer/hyperparameter change. Perception
  stays LIDAR-only (69D slice), locomotion frozen, env V5, train delta=0.04 fixed (no curriculum;
  LR cosine is optimization-side), eval pipeline unchanged, demos sliced not re-collected. Full
  positive-evidence table in iteration_1.md.

- **Anchor reference**: null (paradigm stream — compared to its own-stream anchor
  `state/anchors/offline_rl.json` = 62.98 [60.44, 65.94], non-provisional, 3-seed).

- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none flagged `reopen_candidate:true` on B1/B2) | n/a | n/a | n/a |

Note: the k=1 anti-freeze lever is NOT a reopen candidate — it is carried forward inside this
batch because B1 and B2 never gave it a fair test (both measured diverged actors); B3 re-tests
it once the critic is gated converged.

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | offline_rl / critic value-bounding stabilization + fair k=1 re-test | Fix the universal IQL critic bootstrap divergence with OFN (unit-sphere critic-feature norm) + critic gradient clipping, revert B2's actor stabilizers to the anchor baseline, gate convergence with the bootstrap-divergence probe, then read k=1 (512,256,128)+tau=0.7 vs the 62.98 anchor. | filled |
