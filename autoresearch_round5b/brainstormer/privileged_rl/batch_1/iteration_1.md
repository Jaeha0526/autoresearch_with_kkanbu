# Iteration 1 — Stream `privileged_rl`, Batch 1

## Design context considered
- summary_so_far §6 unknowns: composite is dominated by the δ=0.16 cliff (64%, weight 2.5); B0's critic privilege is only the A* `normalized_waypoints`, never the true obstacle field; the discriminating question is whether unaliased ground-truth obstacle geometry on the **critic side only** lifts high-density success while the actor stays LIDAR-only.
- §12.2 anchor: asymmetry is implemented env-side via `privileged_state` in `go1_navigation_forest_env_v5.py` (verified line 214: `privileged_state = concat([combined_state, normalized_waypoints])`); the standard PPO trainer wires the critic to read it. "Privileged-obs distillation" is the alternative sub-paradigm.
- Immutables (§5): perception LIDAR-only; locomotion frozen; env fundamentals + obstacle-gen fixed; eval pipeline fixed; data scale fixed; core MLP (512,256,128); env=V5; no curriculum.
- B0 recipe (the thing to modify, §4.5): rl_config {entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8}, k=3/75D, warm-start restore from .../000125798400. Anchor 85.83, non-provisional → valid numeric bar.

## Proposal reasoning
**Category chosen: enriched-privileged-critic (asymmetric actor-critic, critic-input enrichment).**

Why this category. B0 already captures the basic asymmetric-critic win, so per the websearch the only remaining lever inside this sub-paradigm is *what the critic conditions on*. The "Informed Asymmetric Actor-Critic" result (arxiv 2509.26000) guarantees that conditioning the critic on any extra ground-truth state signal keeps the policy gradient unbiased — so this is a theoretically clean, low-risk improvement that leaves the deployed (LIDAR-only) actor untouched. It targets exactly the bin that dominates the composite (δ=0.16, 64%, weight 2.5).

The mechanism hypothesis. At high obstacle density the actor's `state` obs (2 base + 64 LIDAR + 9 action-hist) is severely aliased — many distinct, differently-dangerous configurations project to similar LIDAR returns (occlusion, beam saturation). B0's critic only adds the A* waypoints, which encode the *plan* but not the *local hazard field*, so its value/advantage estimates inherit the actor's aliasing. Aliased advantages → noisy, mis-credited policy gradients precisely where the obstacle field is densest → the δ=0.16 collapse. Feeding the critic an *unaliased* ground-truth local-clearance descriptor sharpens the value surface there, yielding cleaner advantages and a policy that commits to safer maneuvers at high density.

Concrete enrichment. In `_get_obs` (strategy=="privileged_rl"), append to `privileged_state` (critic-only) a ground-truth local-hazard descriptor computed from the already-available `info['obstacle_positions']` (padded to max_obstacles=300) and robot pose:
- nearest-K obstacles (K=5), each as body-frame relative `(dx, dy)` and signed surface clearance `(dist - circle_radius - robot_radius)`, sorted by distance → 15 dims;
- scalar min-clearance over all obstacles → 1 dim.
Total +16 dims appended AFTER `normalized_waypoints`. The actor's `state` key is byte-for-byte unchanged (still 75D, LIDAR-only). This is an observation-space addition on the privileged channel, explicitly permitted by §5 ("Observation space — add/remove features"); it is NOT an architectural change to the core MLP (critic hidden sizes stay (512,256,128); only the critic's input width grows, which §5 allows for auxiliary modules).

Mutations relative to B0 (kept minimal + attributable):
1. INTENDED: enrich `privileged_state` with the +16D local-hazard descriptor (the hypothesis).
2. FORCED by (1): `restore_checkpoint_path = None`. B0 warm-started the critic from `.../000125798400`; enriching the critic input changes its first-layer weight shape, so that checkpoint's critic params are no longer load-compatible. Training from scratch is the only valid option and keeps the run self-contained. Compute stays comparable: `num_timesteps=5e8` (500M) ≈ B0's ~506M-step final run.
All other rl_config values are held IDENTICAL to B0 (entropy_cost, lr, discounting, gae_lambda, batch_size, unroll_length, num_timesteps), and k is held at 3 (75D) to match B0 — so the only behavioral change under test is the critic enrichment.

Alternatives weighed and rejected:
- **Privileged-obs teacher→LIDAR-student distillation (DAgger).** Larger departure from the B0 asymmetric-AC recipe (different sub-paradigm, new pipeline), and the websearch flags "To Distill or Decide?" (NeurIPS 2025): distillation underperforms end-to-end when the optimal policy needs info-gathering actions, which this commitment-heavy forest exhibits. Higher risk, weaker attributability vs B0. Rejected for batch-1; a fair fallback for a later batch.
- **Entropy / exploration schedule bump only.** Permitted (not curriculum) but a weak, untargeted lever; doesn't address the value-aliasing root cause the websearch identifies. Could be folded in later if the critic-enrichment win is real but capped.
- **Reverting k=3→k=1.** A legal knob but orthogonal to the hypothesis; changing it would confound attribution against B0 (which is k=3). Held fixed.

## Proposal
- Category: enriched-privileged-critic (asymmetric actor-critic, critic-input enrichment)
- Motivation: B0's composite (85.83) is dominated by the δ=0.16 cliff (64%, weight 2.5). B0's critic privilege is only the A* waypoints, so its value/advantage estimates inherit the actor's high-density LIDAR aliasing. The Informed-Asymmetric-AC theorem lets us add unaliased ground-truth local-clearance geometry to the critic with zero gradient bias and zero change to the deployed LIDAR-only actor — a targeted attack on the bin that dominates the metric.
- Concrete config: modify `go1_navigation_forest_env_v5.py` `_get_obs` (privileged_rl branch) to append a +16D body-frame nearest-K (K=5) obstacle descriptor + scalar min-clearance to `privileged_state` (critic-only); actor `state` unchanged (75D LIDAR-only). Train via `privileged_rl/training_config.py` with rl_config identical to B0 {entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8}, action_history_len=3, δ=0.04 fixed (no curriculum), `restore_checkpoint_path=None` (forced — critic input width changed). 1+2 seed protocol; eval via `privileged_rl/evaluation_config.py` six-density sweep with determinism flags (XLA_FLAGS deterministic + matmul highest).
- Expected outcome: composite > anchor 85.83, target +3 to +6pp, driven almost entirely by δ=0.12 (89→≥93) and δ=0.16 (64→≥75); δ≤0.08 already near-saturated and expected flat. Movement attributable to sharper high-density advantage estimates from the unaliased critic signal.
- Expected falsification: Hypothesis H (enriching the privileged critic with ground-truth nearest-obstacle clearance geometry improves high-density value estimation and thus policy success) is FALSIFIED if the 6-density composite does not exceed the privileged_rl anchor (85.83) by ≥2pp — i.e. if δ=0.12/0.16 success do not rise beyond eval noise (±1.4pp).
- Anchor reference: null (paradigm stream — judged against its own anchor `state/anchors/privileged_rl.json`, composite 85.83).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Immutables self-check: pass — see below

## Immutables self-check (§4.5, all 8, positive evidence)
1. Perception LIDAR only: the +16D descriptor is appended ONLY to `privileged_state` (critic input), used at training time and discarded at eval (the critic is not deployed). The actor `state` key stays exactly 75D = 2 base + 64 LIDAR + 9 action-hist; the evaluated policy reads LIDAR only — OK.
2. Locomotion frozen: no change to the locomotion checkpoint; no gradients flow into it (navigation-only training) — OK.
3. Environment fundamentals fixed: physics, the 30×30 m room, and obstacle-generation logic are untouched; we only READ the existing `info['obstacle_positions']` to compute critic features — OK.
4. Evaluation pipeline fixed: scored on the unchanged six-density sweep with fixed composite weights via the privileged_rl eval config; only the target density varies — OK.
5. Training-data scale fixed: RL paradigm, no demo dataset involved; num_timesteps=5e8 matches B0 — no 10× scale-up — OK.
6. Core MLP (512,256,128) immutable: actor core untouched; critic hidden sizes remain (512,256,128) — only the critic's INPUT width grows by 16, which §5 permits ("auxiliary modules around the core MLP may have their own dimensionalities") — OK.
7. Env = Go1NavigationForestEnvV5: the modification is in `go1_navigation_forest_env_v5.py`; no V3, no new variant — OK.
8. No curriculum: training stays at fixed δ=0.04 (obstacle intensity 1/25) with no density/room/reward/goal schedule across steps; rl_config adds no new optimization schedule beyond B0's — OK.

All 8 clear → finalize.
