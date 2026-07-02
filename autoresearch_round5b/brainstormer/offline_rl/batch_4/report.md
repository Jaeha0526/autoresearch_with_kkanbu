# Brainstormer Report — Stream `offline_rl`, Batch 4

**Stream**: offline_rl
**Batch**: 4
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: offline_rl / magnitude-preserving value-scale bounding — PopArt-style adaptive target normalization + affine-reparameterized q_out/v_out head (+ reward-normalization co-lever), upgraded two-stage gate (bounded AND discriminating), then a fair k=1 read against the 62.98 anchor.
- **Motivation**: B3's 3-turn mechanism analysis localized the universal offline_rl failure to the UNBOUNDED q_out/v_out linear head: OFN bounds the body to the unit sphere so |q|≈‖w_head‖ grows monotonically 1:1 (64→216), the critic collapses to a state/action-blind constant (V std 0.000, Q≡V across actions), advantage≈0, and AWR degenerates to pure BC → composite 62.28 ≈ anchor 62.98 (the BC ceiling). OFN bounds the body but not the head; the batch-4 websearch shows a NAIVE head weight-norm/spectral-clip re-creates that very constant-Q collapse. PopArt is the magnitude-preserving lever that bounds the scale at BOTH the head (POP affine reparam preserves raw outputs/ordering → discrimination by construction) AND the TD target (ART normalizes to unit scale → removes the r̄/(1−γ)≈200 inflation pressure traced to normalize_rewards=false), with non-trainable stats that cannot self-excite — the first intervention that can plausibly produce a bounded AND discriminating critic, finally making the k=1 anti-freeze lever testable.
- **Concrete config**: Mutate the B3 recipe (which mutates B0).
  1. [HEADLINE — NEW] PopArt on the critic value heads in iql_trainer.py: maintain EMA running mean μ / std σ (β≈1e-3, init μ=0/σ=1, σ floor 1e-2) of the Q TD-target (r+γ·V(s')) and the V expectile target; compute the IQL Q-loss and expectile V-loss in NORMALIZED space; POP-reparameterize the q_out/v_out affine heads on each stats update (W←(σ_old/σ_new)·W, b←(σ_old·b_old+μ_old−μ_new)/σ_new) so un-normalized predictions are preserved exactly; un-normalize Q/V (y=σ·ŷ+μ) wherever the AWR advantage Q−V is formed. Applies to both Q heads + V head; actor/policy untouched.
  2. [CO-LEVER — NEW] normalize_rewards=true (flag already wired in base_offline_rl_trainer.py; uses dataset reward_mean/std).
  3. [DROP] B3's OFN (use_critic_output_norm=false) — replaced by PopArt (removes the OFN→head scale-push confound).
  4. [CARRY as inherited step-size safety, not the hypothesis] critic optax.clip_by_global_norm(1.0) on Q+V; critic LR 1e-4 (de-risks the B3 first-attempt NaN).
  5. [STANDING deltas held] (512,256,128) actor core (use_attention=True aux); k=1 via the verified 69D slice astar_traj_frac_f21_h1.hdf5 (concat(obs[:,:66],obs[:,72:75]), reuse — no re-collection).
  6. [ALL else = anchor] IQL; expectile 0.7; temperature 3.0; lr 3e-4 cosine /1000 warmup/min_lr 0.01; batch 256; discount 0.99; target_update_rate 0.005; awr_clip 0–5/max 20; critic_wd 1e-4; critic/value [256,256,256]+attention; reward path_following (proximity 5.0, waypoint 0, velocity_dt 0.5); train δ=0.04.
  Eval: main.py evaluate, offline_rl/evaluation_config.py (iql_mode), six-density sweep + fixed weights, k auto-derived. 1+2 seed staging.
  TWO-STAGE GATE on seed_1 BEFORE any composite read: (G1) iql_critic_bootstrap_divergence_probe.py → q_mean bounded; (G2) iql_critic_head_scale_and_discrimination_probe.py → Q std across actions > 0 AND advantage spread > 0 (NOT BC-DEGENERATE). Promote to seeds 2,3 ONLY if BOTH pass.
  Fallback if PopArt wiring is brittle: SimbaV2-style hyperspherical q_out/v_out head with a concatenated positive shift coordinate (also magnitude-preserving). Explicitly rejected: naive head weight-norm/spectral-clip (re-creates constant-Q collapse).
- **Expected outcome**: PRIMARY (the real test, gate) — a BOUNDED AND DISCRIMINATING critic: normalized q_mean O(unit) with no head-norm runaway, Q std across actions > 0 and non-degenerate advantage spread (vs B3 V std 0.000 / advantage≈0). SECONDARY (conditional on gate) — AWR ≠ BC; 3-seed composite > anchor CI upper 65.94 (Δ ~ +3..+6 vs 62.98), ID densities (0.01–0.04) ≥ anchor, gains at the OOD tail (0.08/0.12/0.16). PRE-REGISTERED §12.3 caveat: even a discriminating critic may not clear 65.94 on the OOD tail because that ceiling is expert-only-coverage driven, not only value-scale.
- **Expected falsification**: The hypothesis "a magnitude-preserving PopArt head+target normalization (+ reward-norm) yields a bounded AND discriminating IQL critic and lets k=1 beat the offline_rl anchor" is FALSIFIED in two stages. PRIMARY GATE: falsified as a critic remedy if seed_1 fails EITHER probe — q_mean still diverges (monotonic head-norm runaway / >1000 TD spike / best_step==0) OR the critic is still BC-degenerate (Q std across actions ≈ 0 / advantage spread ≈ 0). SECONDARY (only if the gate passes): the k=1/value-signal claim is falsified if the 3-seed mean composite does not exceed anchor CI upper 65.94 — attributing the OOD ceiling to the expert-data coverage gap (§12.3) and routing the NEXT batch to slice-only / hybrid offline→online augmentation rather than more critic surgery.
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only obs 69D, PopArt touches only critic value heads; (2) loco frozen, no gradients in; (3) δ=0.04 fixed, reward-norm rescales existing dataset rewards (not an env/reward-structure change); (4) six-density sweep + fixed composite via offline_rl eval config unchanged; (5) reuse 69D k=1 slice, ~10k scale, no re-collection; (6) actor core (512,256,128) held — PopArt re-parameterizes the auxiliary critic/value q_out/v_out Dense(1) heads, NOT the policy core; (7) Go1NavigationForestEnvV5 data + eval; (8) no curriculum — fixed δ throughout, PopArt target stats + reward-norm are optimization-side normalization, not a density/reward schedule.
- **Anchor reference**: null (paradigm stream; measured vs own anchor 62.98 [CI upper 65.94]).
- **Source iteration**: iteration_1.md

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — B1/B2/B3 all reopen_candidate=false) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | offline_rl / magnitude-preserving value-scale bounding | PopArt adaptive target-norm + affine-reparam q_out/v_out head + reward-norm; drop OFN; two-stage bounded+discriminating gate; then fair k=1 vs 62.98 anchor | filled |
