# summary_so_far — Stream d10 (tuning-within-constraint), Batch 2

## Current state relevant to this stream
d10 is a §12.7 tuning stream ("no new losses, no new paradigms, no architectural
changes; core MLP immutable; any other hyperparameter is fair"). Batch-2 re-targets the
current confirmed champion.

Champion (target of d10-B2) = privileged_rl-B2 goal_progress×2 recipe (per
state/blocked.md 2026-07-01 unblock note; the privileged_rl anchor file is still the B0
stub, so champion numbers come from the unblock note / initial-analyzer):
- 3-seed WEIGHTED composite (program.md §2, ADR 0003; per-density central tendency = mean)
  = 88.80, bootstrap CI [87.22, 89.72]; per-seed 87.22 / 89.72 / 89.44 (all > B0 85.83).
- δ0.16 success 77.33% (round's best); 0% timeouts in all 18 cells.
- Residual OOD failure is COLLISION-DOMINATED — the remaining δ0.16 loss is hitting
  obstacles, not timing out. Any d10-B2 claim inside CI [87.22, 89.72] is seed noise, not
  improvement.

Champion config (worktrees/privileged_rl/B2-E1/.../privileged_rl/training_config.py):
- Asymmetric actor-critic: policy `state` (75D = 2 base + 64 LIDAR + 9 action-hist);
  critic `privileged_state` (+16D nearest-K signed clearance descriptor).
- Reward scales: goal_reached=250, goal_progress=100 (2×B0), waypoint_progress=10,
  goal_distance=-0.01, collision=-10, boundary=-0.5, fall=-50, velocity_smoothness=-1.
- max_velocity=[1.5,0.8,1.2]; PPO entropy_cost=0.0112, lr=5e-4, γ=0.9951, λ=0.9542,
  batch 6400, num_envs 256, unroll 25, clip 0.2, num_timesteps 5e8.

Env-side grounding (go1_navigation_forest_env_v5.py): the existing `boundary` term
(_cost_boundary, weight −0.5) is a POSITION-ONLY proximity barrier — a clipped 1/min_dist
penalty that fires inside d_safe = d_coll + 0.5 m, INDEPENDENT of robot speed. The env
already computes a signed min-surface clearance (global_min_clearance) and per-obstacle
clearances (critic's 16D descriptor) and has robot velocity — so a VELOCITY-COUPLED
braking term (penalize speed / reward deceleration when clearance is low, or a
time-to-collision penalty) is cheap to add and reuses existing geometry.

## d10's ASSIGNED LEVER (d10-B1 part-7 + 2026-07-01 unblock note)
Install a decelerate-near-contact primitive by pairing (1) a MODEST PPO entropy
(~0.001–0.002 was the d10-B1 recommendation, framed vs the pure_rl base 0.000172; note
the champion's entropy is already 0.0112 — resolving the entropy setting relative to the
champion is a tension for the brainstormer) with (2) an explicit clearance/braking reward
TERM (the d06 / pure_rl-B2 lever) — negative-reward-on-low-clearance-while-moving, or
speed-penalty-near-obstacle. Target: convert the brakeless, density-blind commit law
(d10-B1 Turn 3: robot hits obstacles at full ~1.5 m/s with no pre-event deceleration) into
a decelerate-near-contact law, attacking the δ0.16 commit-law VARIANCE. Diagnostic already
built: tools/braking_primitive_approach_probe.py (brake ratio + pre-event decel ratio).

## Redundancy guards (hard)
- AVOID entropy-only / obs-noise — d10-B1 + pure_rl-B1 proved these variance-bound at δ0.16
  (null). The braking TERM is the load-bearing part.
- Do NOT duplicate d11-B2 = raise the EXISTING collision coefficient and/or lower the
  ~0.75 m/s forward-speed cap (single existing-hyperparameter tuning).
- Do NOT duplicate privileged_rl-B2's goal_progress lever.
- d10's distinct lever = install a NEW velocity-coupled clearance/braking reward term
  (distinct from the position-only `boundary` barrier and from a coefficient bump).

## Relevant prior websearch (d10 batch-1)
Batch-1 established the entropy/generalization side: max-entropy exploration (ExpGen) lifts
mid-band generalization but is variance-bound at the contact-limited densest cell; entropy
supplies breadth, not caution. Batch-1 did NOT search braking/clearance reward shaping —
that is exactly this batch's gap.

## Known open questions (this batch's search targets)
1. How to shape a decelerate/brake-near-obstacle reward for PPO nav: clearance-based
   (penalize speed when min-clearance low) vs time-to-collision (TTC) based — which shape
   (linear, exponential barrier, potential-based)?
2. Reward-hacking / over-conservatism risk: a braking penalty can freeze the policy or
   trade δ0.16 collisions for timeouts (champion has 0% timeouts — a regression risk). How
   does the field prevent the "lazy/frozen agent"?
3. Entropy × dense-safety-shaping interplay: does entropy fight a braking penalty; does
   potential-based shaping preserve the optimal policy (Ng 1999) so the term doesn't
   distort the goal objective?
