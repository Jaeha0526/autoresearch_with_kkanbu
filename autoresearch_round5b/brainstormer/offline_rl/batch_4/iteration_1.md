# Iteration 1 — Stream `offline_rl`, Batch 4

## Design context considered
- summary_so_far §6 unknowns: (1) does a magnitude-PRESERVING head/target normalization restore a bounded+discriminating critic where OFN failed; (2) the gate must reject a bounded-but-constant critic; (3) pre-registered §12.3 data-coverage ceiling.
- B3 mechanism (parts 5/6/7): leak is the UNBOUNDED q_out/v_out linear head; OFN bounds the body so |q|≈‖w_head‖ grows 1:1 (64→216); critic collapses to a state/action-blind constant (V std 0.000) → advantage≈0 → AWR≡BC → composite=BC ceiling. B3 part 7 prescribes the value-side ladder: rung 1 constrain the head (magnitude-preserving), rung 2 reward normalization co-lever, rung 4 add an advantage-discrimination gate, rung 5 only then test k=1; if a discriminating critic still stalls → route to data augmentation.
- Websearch headline: PopArt is the best dual-purpose lever (target-scale ART + output-preserving affine POP) — bounds scale without degenerating advantage. Naive head weight-norm/spectral-clip explicitly rejected (re-creates the constant-Q collapse).
- §5 immutables block (8 items) + §12.3 expert-only freeze, held in view.
- Codebase: normalize_rewards already wired (base_offline_rl_trainer.py uses dataset reward_mean/std); q_out/v_out are nn.Dense(1) heads (critic_networks.py:179, value_networks v_out) — the exact affine head PopArt re-parameterizes. IQL/CQL trainers wired (§12.3); PopArt is a normalization addition to IQL (not a new algorithm/loss).

## Proposal reasoning
The whole B1→B3 arc is a single failure: a self-exciting value-scale runaway that hides in whatever component is left unconstrained (B1 critic→NaN; B2 actor mis-targeted; B3 OFN pushed the scale into the unbounded head). B3 localized the carrier exactly. The websearch and B3 part 7 converge on the same fix class, and the websearch adds the decisive refinement: the head fix must be MAGNITUDE-PRESERVING or it re-creates the very constant-Q collapse. PopArt is the unique lever that hits the scale at BOTH the head (POP affine reparam keeps raw outputs/ordering → preserves discrimination by construction) and the TD target (ART normalizes to unit scale → removes the r̄/(1−γ)≈200 inflation pressure that drives the runaway). This makes the divergence source structurally absent rather than merely clipped (B3 clip(1.0)/LR 1e-4 bounded the step, not the fixed point).

Alternatives weighed and rejected:
- Naive head weight-norm / spectral-norm / L2 on q_out (B3 rung 1 literal): rejected — websearch shows it strips the discriminating magnitude → the same constant collapse. PopArt is the magnitude-preserving form of the same rung.
- SimbaV2 hyperspherical head with shift coordinate: kept as FALLBACK (also magnitude-preserving) if PopArt wiring proves brittle; PopArt preferred because it additionally fixes the target scale (dual-purpose) with stats that are non-trainable (cannot self-excite).
- Reward normalization alone: rejected as standalone (PARS: weak, helps IQL less in-sample) → kept as the cheap CO-LEVER that attacks the input-scale source the dataset stats expose.
- DR3 / critic LR 5e-5: weaker (Adam re-normalizes per-coordinate, B3 debug confirmed); deferred.
- Re-adding actor stabilizers / touching policy core: forbidden by B3 part 7 and §5.

Keep OFN? No — drop it. B3 proved OFN-only forces the scale entirely into the head; PopArt is the principled replacement (head + target). Dropping OFN keeps attribution clean: B3 = OFN-only (failed), B4 = PopArt. Carry B3's critic grad-clip(1.0) and critic LR 1e-4 as inherited step-size SAFETY (clearly not the hypothesis) to avoid re-introducing the first-attempt NaN risk while PopArt does the mechanism work. Keep the mandated (512,256,128) actor core and the k=1 69D slice (no re-collection).

Gate upgrade (B3 part 7 rung 4, required): before reading any composite on seed_1, run BOTH probes — iql_critic_bootstrap_divergence_probe.py (bounded q_mean) AND iql_critic_head_scale_and_discrimination_probe.py (Q std across actions > 0, NOT BC-DEGENERATE). Promote to seeds 2,3 ONLY if BOTH pass. This is the explicit fix for "the old gate would pass a bounded-but-constant critic."

## Proposal
- Category: offline_rl / magnitude-preserving value-scale bounding — PopArt-style adaptive target normalization + affine-reparameterized q_out/v_out head (+ reward-norm co-lever), upgraded two-stage gate (bounded AND discriminating), then a fair k=1 read.
- Motivation: B3 localized the universal offline_rl failure to the unbounded q_out/v_out head → constant critic → advantage≈0 → AWR≡BC ceiling (62.28≈62.98). OFN bounds the body but not the head; a naive head clip re-creates the collapse. PopArt bounds the scale at the head (POP, output-preserving) AND the target (ART, kills r̄/(1−γ)≈200 inflation) WITHOUT degenerating advantage — the first lever that can plausibly yield a bounded AND discriminating critic, finally making the k=1 anti-freeze lever testable.
- Concrete config: Mutate the B3 recipe (which itself mutates B0):
  1. [HEADLINE — NEW] PopArt on the critic value heads. Implement adaptive target normalization in iql_trainer.py: maintain running mean μ and std σ (EMA, e.g. β=1e-3, init μ=0/σ=1, σ floor 1e-2) of the TD target for the Q heads (target = r + γ·V(s')) and the expectile target for the V head; compute the IQL Q-loss and expectile V-loss in NORMALIZED target space; and re-parameterize the q_out/v_out affine heads with POP (on each μ,σ update, rescale head kernel W←(σ_old/σ_new)·W and bias b←(σ_old·b_old+μ_old−μ_new)/σ_new) so un-normalized predictions are preserved exactly. Un-normalize Q/V (y=σ·ŷ+μ) wherever the AWR advantage Q−V is formed so the policy objective sees real-scale advantage. Apply to both Q heads + the V head; actor/policy untouched.
  2. [CO-LEVER — NEW] normalize_rewards=true (flag already wired; uses dataset reward_mean/std) to shrink the per-step reward scale feeding the bootstrap target.
  3. [DROP] B3's OFN (use_critic_output_norm=false) — replaced by PopArt as the principled head+target normalization (avoids the OFN→head scale-push confound).
  4. [CARRY as inherited safety, not hypothesis] critic grad-clip optax.clip_by_global_norm(1.0) on Q+V; critic LR 1e-4. (De-risks the first-attempt NaN; PopArt is the mechanism.)
  5. [STANDING deltas held] (512,256,128) actor core (use_attention=True aux); k=1 via the verified 69D slice astar_traj_frac_f21_h1.hdf5 (concat(obs[:,:66], obs[:,72:75]), reuse — no re-collection).
  6. [ALL else = anchor] IQL; expectile 0.7; temperature 3.0; lr 3e-4 cosine /1000 warmup/min_lr 0.01; batch 256; discount 0.99; target_update_rate 0.005; awr_clip 0–5/max 20; critic_wd 1e-4; critic/value [256,256,256]+attention; reward path_following (proximity 5.0, waypoint 0, velocity_dt 0.5); train δ=0.04.
  Eval: main.py evaluate with offline_rl/evaluation_config.py (iql_mode), six-density sweep + fixed weights, k auto-derived from the 69D checkpoint. 1+2 seed staging.
  TWO-STAGE GATE on seed_1 BEFORE any composite read: (G1) iql_critic_bootstrap_divergence_probe.py → q_mean bounded (no monotonic head-norm runaway, no >1000 TD spike, best_step>0); (G2) iql_critic_head_scale_and_discrimination_probe.py → Q std across actions > 0 AND advantage spread > 0 (NOT BC-DEGENERATE). Promote to seeds 2,3 only if BOTH pass.
  Fallback if PopArt wiring is brittle: SimbaV2-style hyperspherical q_out/v_out head with a concatenated positive shift coordinate (also magnitude-preserving). Reject: naive head weight-norm/spectral-clip (re-creates constant-Q collapse).
- Expected outcome:
  - PRIMARY (gate, the real test): a BOUNDED AND DISCRIMINATING critic — q_mean stays O(unit) in normalized space (no 64→216 head-norm runaway), and Q std across actions > 0 with non-degenerate advantage spread — vs B3's V std 0.000 / advantage≈0. This is the first time a fair AWR signal exists.
  - SECONDARY (conditional on the gate passing): with a real advantage, AWR ≠ BC; 3-seed mean composite > anchor CI upper 65.94 (Δ ~ +3..+6 vs 62.98), ID densities (0.01–0.04) holding ≥ anchor, gains concentrated at the up-weighted OOD tail (0.08/0.12/0.16).
  - PRE-REGISTERED §12.3 caveat: even a discriminating critic may not clear 65.94 on the OOD tail because that ceiling is expert-only-coverage driven, not only value-scale.
- Expected falsification (two-stage, mirroring B3): The hypothesis "a magnitude-preserving PopArt head+target normalization (+ reward-norm) yields a bounded AND discriminating IQL critic and lets k=1 beat the offline_rl anchor" is FALSIFIED as follows. (PRIMARY GATE) Falsified as a critic remedy if seed_1 fails EITHER probe — q_mean still diverges (monotonic head-norm runaway / >1000 TD spike / best_step==0) OR the critic is still BC-degenerate (Q std across actions ≈ 0 / advantage spread ≈ 0). (SECONDARY, only if the gate passes) the k=1/value-signal claim is FALSIFIED if the 3-seed mean composite does not exceed anchor CI upper 65.94 — in which case the converged-AND-discriminating-but-flat result attributes the OOD ceiling to the expert-data coverage gap (§12.3), routing the NEXT batch to slice-only / hybrid offline→online augmentation rather than more critic surgery.
- Anchor reference: null (offline_rl is a paradigm stream; measured vs its own anchor 62.98 [CI upper 65.94]).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none; B1/B2/B3 reopen_candidate=false)
- Immutables self-check: pass — all 8 §5 immutables respected (see below)

## §5 immutables self-check (positive evidence)
1. Perception LIDAR-only: obs = 66D (base+LIDAR) + 3·k action history (k=1, 69D); PopArt touches only critic value heads — no depth/camera/RGB feature added — OK.
2. Locomotion frozen: offline RL trains the nav policy only; loco checkpoint untouched, no gradients into it — OK.
3. Environment fundamentals fixed: train δ=0.04, room/physics/obstacle-gen unchanged; reward normalization is a rescale of EXISTING dataset rewards by dataset stats, not an env/reward-structure change — OK.
4. Evaluation pipeline fixed: main.py evaluate with offline_rl/evaluation_config.py (iql_mode), six-density sweep + fixed composite weights; only target density varies — OK.
5. Training-data scale fixed: reuse the 69D k=1 slice astar_traj_frac_f21_h1.hdf5 (sliced from the canonical k=3 bundle), ~10k-scale, no re-collection, no 10× — OK.
6. Core MLP (512,256,128) immutable: actor/policy core = (512,256,128) (mandated port held); PopArt re-parameterizes the CRITIC/VALUE q_out/v_out Dense(1) affine heads, which are auxiliary value modules around the core, NOT the policy core — OK.
7. Env = Go1NavigationForestEnvV5: training data and the offline_rl eval config are V5; no V3/new variant — OK.
8. No curriculum: training stays at fixed δ=0.04 throughout; PopArt running target stats and reward normalization are optimization-side target/reward normalization (no density/room/reward-weight schedule over training steps) — OK.
All 8 clear → finalize.
