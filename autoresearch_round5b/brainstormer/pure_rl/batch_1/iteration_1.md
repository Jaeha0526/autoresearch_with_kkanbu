# Iteration 1 — Stream `pure_rl`, Batch 1

## Design context considered
- **Unknowns (summary_so_far §6):** (a) is the OOD collapse a perceptual-robustness vs policy-capacity failure; (b) how much OOD lift is reachable without losing saturated low densities; (c) is low entropy a secondary cause.
- **§12.1 anchors:** training_config at `pure_rl/training_config.py`; rewards collision=-10/fall=-50/goal_reached=250/goal_progress=50/goal_distance=-0.01/boundary=-0.5/velocity_smoothness=-1; symmetric critic; action_history_len knob (B0 used k=3).
- **§5 permissions:** observation space may change encodings/normalization; "exploration noise" schedules are explicitly NOT curriculum. §5 immutables: LIDAR-only, frozen loco, fixed env fundamentals, fixed eval pipeline, fixed data scale, core MLP (512,256,128), Go1NavigationForestEnvV5, no curriculum (δ=0.04 fixed across steps).
- **B0 recipe to mutate (§4.5):** rl_config {entropy_cost 1.72e-4, lr 8.46e-4, discounting 0.9908, gae_lambda 0.9359, batch 10240, unroll 20, num_timesteps 5e8}, restore from `.../20260409_014959/.../000402739200`, core MLP (512,256,128), symmetric critic, V5 75D k=3. Anchor 83.0 (non-provisional, numerically usable).
- **Anchor inventory:** paradigm stream → compared against own anchor (`state/anchors/pure_rl.json` = 83.0). No anchor_reference list needed (ADR 0009 paradigm-class policy).

## Proposal reasoning
The composite mass is entirely OOD (δ≥0.08 carries 6.0/9.0 of the weight) and the policy is already saturated in-distribution. With δ fixed at 0.04 and curriculum forbidden, I cannot show the policy denser *environments* during training — the only train-time surface that can be made to *resemble* a denser scene is the **observation**. Denser forests yield LIDAR scans that are noisier, more cluttered, and have more short-range returns; a policy that overfits to the clean, sparse δ=0.04 scan will mis-read the busier OOD scan. So the sharpest, most genuine single-mechanism test is **fixed-level LIDAR observation-noise injection during PPO training**: it directly probes unknown (a) — if injecting perceptual noise at train time recovers OOD success, the bottleneck was perceptual brittleness; if it does not, the bottleneck is decision/capacity and batch-2 pivots to reward shaping / encoder structure. Either outcome teaches us *why* pure_rl generalizes or fails across densities, which is the §1 "genuine experiment" bar.

This is also the websearch's #1-ranked lever (highest confidence, lowest implementation risk) and is cleanly immutables-safe: it is an observation-space transform (§5 explicitly permits changing observation encodings), the noise *level is held constant across all training steps* (so it is not curriculum — and §5 explicitly calls exploration-noise schedules non-curriculum anyway), and it touches neither the env's obstacle-generation/physics nor the eval pipeline (eval observations stay clean).

Alternatives weighed and rejected for *this* slot:
- **Reward shaping (risk-aware Safety-Potential term):** plausible (websearch lever #3) but changes two things at once relative to B0 (reward structure + tuning), is harder to attribute, and answers a downstream question. Better as batch-2 *if* noise injection shows the bottleneck is not perceptual. Deferred.
- **LIDAR encoder swap (attention/PointNet aux head):** websearch flags it double-edged ("powerful-encoder pitfall"), higher risk, and it crowds the core-MLP immutability boundary. Highest risk, lowest confidence. Rejected for batch-1.
- **Higher constant entropy / k=1 revert:** minor knobs; websearch explicitly ranks them below noise injection. Keeping k=3 (B0's value) also maximizes attributability — I change *only* the noise mechanism.

Mutation discipline (§4.5): I keep every B0 rl_config hyperparameter, the restore base, the core MLP, the symmetric critic, the reward weights, and k=3 **identical to B0**, and add exactly one new knob — a fixed LIDAR observation-noise std applied to the 64-beam scan during training only. This makes the batch-1 vs B0 comparison a clean A/B on a single mechanism.

## Proposal
- **Category:** pure_rl / observation-robustness regularization (fixed-level LIDAR noise injection during PPO)
- **Motivation:** All anchor headroom is OOD (δ≥0.08; deepest hole δ=0.12 @ 69%); curriculum is forbidden and δ is locked at 0.04, so the only train-time lever that makes inputs resemble denser scenes is observation perturbation. Test whether perceptual brittleness (not policy capacity) drives pure_rl's density collapse.
- **Concrete config (mutation of pure_rl-B0 recipe):**
  - Start from B0's recipe verbatim: `rl_config` entropy_cost=1.72e-4, learning_rate=8.46e-4, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8; `restore_checkpoint_path` = `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`; `hparam_path` = `data/navigation/pure_rl/75D/hparam_tuning/Go1NavigationForestEnvV5_optuna_20260409_052516/best_params.json`; core MLP policy+value (512,256,128); symmetric critic; V5 obs with `action_history_len=3` (k=3, 75D) — all unchanged.
  - **Single change:** add a training-only LIDAR observation-noise term. In `ENV_CONFIG` add `lidar_noise_std` and apply additive Gaussian noise to the 64-beam LIDAR component of the observation at each timestep: `lidar_obs += N(0, σ)` with **σ = 0.05 in normalized-range units** (≈0.5 m on the 10 m `max_range`), then clip the LIDAR obs back to its valid normalized range. σ is a **constant** for the whole run (no schedule). Builder: implement as a config-gated perturbation in the V5 obs construction / training wrapper; gate it so it is active during training and **off at evaluation** (eval pipeline immutable — clean scans). Suggested seed-1 value σ=0.05; σ is the primary tunable for any follow-up.
  - 1+2 seed protocol (seeds [1],[2,3]) per §4.4; scored 6-density vs anchor 83.0.
- **Expected outcome:** OOD densities rise — δ=0.12 from 69% toward ~78-82% (+9-13 pp), δ=0.16 73%→~78-82% (+5-9 pp), δ=0.08 87%→~89-91% (+2-4 pp) — while δ≤0.04 holds at ~96-100%. Projected weighted composite ≈ **87-90** (Δ ≈ **+4 to +7** over anchor 83.0). Mechanism: forcing robustness to perceptual noise at the training density regularizes the policy against the noisier/cluttered scans that dominate denser OOD scenes.
- **Expected falsification:** Hypothesis H (fixed-level LIDAR observation-noise injection during PPO training improves pure_rl OOD density generalization) is FALSIFIED if the 3-seed mean composite does not exceed the anchor (83.0) by ≥3 points — equivalently, if OOD success at δ≥0.08 does not rise by ≥5 pp without a >2 pp in-distribution (δ≤0.04) loss.
- **Anchor reference:** null (paradigm stream — compared against own anchor `state/anchors/pure_rl.json` = 83.0, non-provisional, per ADR 0009 paradigm-class policy).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist in this stream)
- Immutables self-check: pass — see below.

## §4.5 Immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only:** the only sensor remains the 64-beam LIDAR; noise is *added to LIDAR beams*, no depth/camera/RGB feature introduced — OK.
2. **Locomotion frozen:** loco checkpoint untouched and still referenced by absolute path; no gradients into it; restore base is the navigation policy — OK.
3. **Environment fundamentals fixed:** physics, 30×30 m room, and obstacle-generation logic are unchanged; the noise is an observation-space transform on the LIDAR reading, not a change to how obstacles/physics are generated — OK (§5 permits "change encodings").
4. **Evaluation pipeline fixed:** the six-density sweep and composite weighting are unchanged; noise is gated OFF at eval so scans are clean; only the training observation is perturbed — OK.
5. **Training-data scale fixed:** pure RL uses no demo dataset; nothing is scaled up — OK.
6. **Core MLP (512,256,128) immutable:** `network_factory.policy_hidden_layer_sizes` and `value_hidden_layer_sizes` stay (512,256,128); no auxiliary perception head added (noise is applied to the raw obs, not via a new module) — OK.
7. **Env = Go1NavigationForestEnvV5:** unchanged; not V3, not a new variant — OK.
8. **No curriculum:** `lidar_noise_std` is a single constant applied identically at every training step; δ stays 0.04, room size, obstacle params, reward weights, and goal distribution are all fixed across training steps; the perturbation is fixed-level (not ramped) and §5 explicitly classifies exploration-noise as non-curriculum — OK. (A ramped/scheduled noise level would be the VIOLATION to avoid; this config does not schedule it.)

All 8 clear → finalize.
