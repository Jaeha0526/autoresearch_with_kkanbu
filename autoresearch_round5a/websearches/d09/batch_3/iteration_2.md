# Iteration 2 — Stream `d09`, Batch 3

## kkanbu's request
(verbatim summary) kkanbu declined ENOUGH: the picture tilts cleanly toward the ABS reach-avoid /
safety-critic route, but the load-bearing unknown is whether a reach-avoid / CBF-style safety
VALUE can actually be trained from our BEHAVIOR-CLONED LIDAR + closing-speed setup (offline, not
online RL). It flagged that its own Occam instinct wants to wave past this — "and that's the tell
I distrust." Run term (2) first. Three terms:
1. "reach-avoid value function auxiliary head frozen policy braking gate parallel branch gradient isolation"
2. "control barrier function value learning offline imitation behavior cloning closing-speed" (RUN FIRST)
3. "density discriminative feature embedding architectural ablation without augmentation point cloud"

## Search terms used
1. "control barrier function value learning offline imitation behavior cloning closing-speed safety"
2. "reach-avoid value function auxiliary head frozen policy braking gate parallel branch gradient isolation"
3. "density discriminative feature embedding architectural ablation without augmentation point cloud"

## Findings

### Term 1 (feasibility crux): offline CBF / safety-value from BC data
- [2025, V-OCBF] "Learning Safety Filters from Offline Data via Value-Guided Offline Control
  Barrier Functions" (2512.10822) — learns a neural CBF **entirely from offline demonstrations,
  model-free**, via a finite-difference barrier recursion B(xₜ)=min{ℓ(xₜ), maxᵤ B(xₜ₊₁)} +
  **expectile regression** (IQL-style) to avoid OOD actions. Demonstrated as **BC+V-OCBF**.
  CAVEAT: used as a **downstream QP safety filter** on the BC controller's output, NOT jointly
  trained / not an aux critic. URL: https://arxiv.org/html/2512.10822v1
- [2025, CCBF] "Learning Conservative Neural Control Barrier Functions from Offline Data"
  (2505.00908) — neural CBF trained CQL-style; **needs MIXED demonstrations (both successful and
  unsafe/collision trajectories)** — unsafe trajectories are essential to train the descent
  constraint. Conservatism term ℒ_c penalizes high safety values at randomly-sampled (OOD) states.
  Also used as a QP filter, not an aux critic. URL: https://arxiv.org/html/2505.00908v2
- [2022] "End-to-End Imitation Learning with Safety Guarantees using CBFs" (2212.11365) — treats a
  safe optimization-based controller as the IL expert; the learned policy provably inherits the
  expert's safety. URL: https://arxiv.org/pdf/2212.11365

### Term 2: reach-avoid value + gradient-isolation mechanism
- [RSS 2021, Hsu et al] "Safety and Liveness Guarantees through Reach-Avoid RL" (2112.12288) — the
  reach-avoid value formulation ABS builds on; the safety filter relies directly on the **gradient
  of the learned value**, so value SMOOTHNESS is critical. URL: https://arxiv.org/pdf/2112.12288
- [PPG] "Phasic Policy Gradient" — the gradient-isolation precedent: train the auxiliary VALUE head
  in a **separate phase with DETACHED gradients** so it does not disturb the policy trunk; "the
  value function can still train from the full gradient during the auxiliary phase." Direct
  template for an aux safety-value head that does NOT steal goal-circuit gain (the B1 guard).
  URL: https://vitalab.github.io/article/2020/09/25/Phasic-Policy-Gradient.html

### Term 3: DDFE architecture stripped of augmentation
- [no exact ablation found] Closest: "Density-invariant Features for Distant Point Cloud
  Registration" (2307.09788) and a GAT registration paper — density-invariant descriptors via
  architecture; the specific DDFE-without-augmentation ablation was NOT located. Treat as a DEAD
  END for now. URL: https://arxiv.org/pdf/2307.09788

## Interpretation (1-3 sentences)
Feasibility question (b) is ANSWERED YES: a clearance/closing-speed safety VALUE is trainable from
offline BC data (V-OCBF model-free recursion; CCBF needs mixed success+collision data — which the
project's demos contain, cf. the mixed-quality offline-RL finding). The SHARP caveat: every offline
precedent deploys the safety value as a **downstream QP filter** — exactly the B2-falsified shape —
so the d09-distinct move must instead make it an **auxiliary head trained INTO the policy** (PPG-style
detached-gradient isolation guards the B1 lesson), or a parallel ABS-style reach-avoid branch, so
the clearance/closing-speed signal shapes the actual braking/turn law rather than post-hoc clamping it.
