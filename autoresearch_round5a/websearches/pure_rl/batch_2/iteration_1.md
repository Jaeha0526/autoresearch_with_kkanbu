# Iteration 1 — Stream `pure_rl`, Batch 2

## kkanbu's request
(verbatim, session 77e8273d-922e-4db9-b60b-fdb6948fb65f, learn=False)

> Three terms, ordered by what would actually change the design rather than confirm it.
> First: "time-to-collision reward shaping reinforcement learning navigation" — the
> inverse-TTC form is the canonical single-scalar risk signal folding distance and closing
> velocity, and I want the literature on whether it's been used as a gated reward term rather
> than a hard constraint. Second, and this is the one I care most about because it targets the
> known hazard: "actuation-limited deceleration command tracking legged locomotion safety" or
> "deceleration budget control barrier function bounded braking" — the blunt sibling failure
> converted collisions into FALLS, so the load-bearing question is how others cap commanded
> decel to a frozen low-level controller's absorbable budget. That's the difference between a
> real fix and just relocating the failure mode. Third: "avoiding conservative global slowdown
> reward shaping collision avoidance Pareto" — I need the field's read on how a closing-speed
> penalty avoids the degenerate over-braking solution, because my two-sided falsifier exists
> precisely to catch a d0.16 gain bought by regressing the low-density bands. I'd rather know
> upfront where that trade has been characterized than discover it as a mirror-image trap in
> the sweep.
>
> I won't say ENOUGH — the websearch summary already nails the TTC form and the
> action-dependence caveat, but the decel-budget / fall-absorption literature is the genuine
> gap. That's the part the sibling failure proved I don't yet understand mechanistically, and a
> score I can't explain mechanistically isn't a real result to me. So run the second term first
> if you only run one.

## Search terms used
1. "time-to-collision reward shaping reinforcement learning navigation"
2. "deceleration budget control barrier function bounded braking legged locomotion safety actuation-limited" (kkanbu's priority term; merged the two phrasings he offered)
3. "avoiding conservative global slowdown reward shaping collision avoidance Pareto reinforcement learning"

## Findings

### Term 1: "time-to-collision reward shaping reinforcement learning navigation"
- [Zhai et al. AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach (Tfresh)" — uses a time-to-collision *force* as the shaped reward signal; reports **expected collision TIME represents collision risk better than distance-to-obstacle**, the single most on-point precedent for replacing B1's distance-gated braking with a TTC/closing-speed signal. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797 (search-summary fidelity; ACM paywalled abstract)
- [Hilleli & El-Yaniv 2024] "RUMOR: RL for Understanding a Model of the Real World for Navigation in Dynamic Environments" — model-based nav in dynamic obstacle fields; relevant as TTC-style risk in dynamic settings. URL: https://arxiv.org/pdf/2404.16672 (search-summary only)
- [Lee et al. 2024] "Robot Navigation with Entity-Based Collision Avoidance using Deep RL (EB-CADRL)" — DEEP FETCH: uses entity-specific **distance-based** proximity penalties, explicitly NOT TTC; the fetch summary itself flags the limitation — "distance alone doesn't capture collision *urgency* — a robot moving toward an entity faces different risk than a stationary one ... relative velocity matters more than absolute distance." A clean negative-control: confirms WHY a distance-gated brake (B1's failure shape) under-reacts to carried closing speed. URL: https://arxiv.org/html/2408.14183v1
- [MDPI Maritime 2025] "Navigating the Trade-Offs: Quantitative Analysis of RL Reward Functions for Maritime Collision Avoidance" — PPO reward-weight sweep mapping safety-vs-mission-time; relevant to term 3. URL: https://www.mdpi.com/2077-1312/13/12/2233 (403 on deep fetch; search-summary only)

### Term 2: "deceleration budget control barrier function bounded braking legged locomotion safety actuation-limited" (kkanbu's priority)
- [So, Fan et al. 2024] "Learning Performance-oriented Control Barrier Functions Under Complex Safety Constraints and Limited Actuation" — DEEP FETCH: bakes the actuation limit INTO the invariance condition itself — the CBF must satisfy `max_{u in U}{L_f h + L_g h·u + γ·h(x)} >= 0` over the admissible control polyhedron U, so feasibility under bounded actuation is automatic rather than a post-hoc clip. A discount factor **γ tunes conservatism (lower γ → larger control-invariant set)**, and an HJ-reachability loss maximizes safe-set volume to counter over-conservatism. Directly answers "how do others cap commanded decel to what the controller can absorb": constrain to U up front, don't relocate the failure. URL: https://arxiv.org/html/2401.05629
- [Goswami et al. 2023] "Safe Legged Locomotion using Collision Cone Control Barrier Functions (C3BF)" — DEEP FETCH: barrier `h = <p_rel, v_rel> + ||p_rel||·||v_rel||·cos(φ)` is built on the **relative (closing) velocity**, not distance — the safety term ACTIVATES only when the closing-velocity vector points into the collision cone, and the QP yields `u* = 0` (no intervention) when the margin is satisfied → **minimal-intervention, no unnecessary braking**. Runs as a filter LAYER atop a reference controller, the exact "frozen loco controller" pattern. This is the strongest single template for a closing-speed-GATED, non-over-conservative penalty. URL: https://arxiv.org/html/2309.01898v3
- [Csomay-Shanklin et al. 2020] "Multi-Layered Safety for Legged Robots via CBFs and MPC" — CBF+MPC for simultaneous safe foot placement and dynamic STABILITY; relevant to the fall-rate-guard requirement (decel that respects stability margins). URL: https://arxiv.org/pdf/2011.00032 (search-summary only)
- [2025] "Braking within Barriers: Constructive Safety-Critical Control for Input-Constrained Vehicles via the Backup Set Method" — input-constrained braking via backup sets; on-topic for actuation-limited braking. URL: https://arxiv.org/html/2510.15797 (search-summary only)

### Term 3: "avoiding conservative global slowdown reward shaping collision avoidance Pareto reinforcement learning"
- [MDPI Maritime 2025] (same paper as term 1) — by **systematically varying PPO reward weights**, quantitatively maps the Pareto trade-off between collision-avoidance safety and mission time; the field's read that a heavier safety/collision penalty buys safety at the cost of slower completion — the exact degenerate the two-sided falsifier guards. URL: https://www.mdpi.com/2077-1312/13/12/2233 (403 deep fetch; search-summary)
- [SAFER 2022] "Safe Collision Avoidance using Focused and Efficient Trajectory Search with RL" — treats an unsafe state as a **conservative signal for imminent collision used as a learning signal to reduce its activation frequency AND avoid stop-and-go behaviors** — a precedent for a risk-gated penalty that does not collapse to global slowdown. URL: https://arxiv.org/html/2209.11789 (search-summary)
- [Okada et al. 2021] "Reward Shaping with Subgoals for Social Navigation" — subgoal-based shaping that maintains progress; relevant to keeping low-density bands fast under a new penalty. URL: https://arxiv.org/pdf/2104.06410 (search-summary)

## Interpretation (1-3 sentences)
The decel-budget gap kkanbu flagged as load-bearing has a strong, transferable answer: the
**Collision-Cone CBF (C3BF)** formulates safety on the *closing velocity* and only intervenes
when the approach vector enters the collision cone — a minimal-intervention, frozen-controller
filter that is the literature's cleanest realization of "closing-speed-gated, not globally
conservative," while the **limited-actuation CBF (γ-tunable)** shows how to bound commanded
decel to the controller's absorbable set up front (the fix for the d10-B2 collisions→falls
failure). On the reward side, TTC-force shaping (Tfresh) confirms expected-collision-TIME beats
distance as the risk signal, and the maritime PPO weight-sweep + SAFER's stop-and-go avoidance
characterize exactly the global-slowdown Pareto the two-sided falsifier is built to detect.
