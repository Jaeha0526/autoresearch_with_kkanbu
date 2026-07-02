# Iteration 1 — Stream `privileged_rl`, Batch 3

## kkanbu's request
kkanbu directed the searches at the two things that distinguish this stream: the far-horizon speed prior and the privileged-critic lever. Verbatim:

> The mechanism finding is clean and it points somewhere specific, so I'll direct the searches at the two things that actually distinguish this stream: the far-horizon speed prior and the privileged-critic lever. Three terms:
>
> 1. `braking-distance-constrained velocity control barrier function fixed deceleration limit reachability` — this is the load-bearing one. The frozen-loco brake ceiling isn't a reward-tuning problem, it's a HARD kinematic constraint: enter slow enough to stop given a fixed decel budget. That's a control-barrier / reachability framing, and it's the honest way to encode 'the low level can't decelerate faster than X.' I want the braking-distance / stopping-sight-distance form, not the generic CBF form.
>
> 2. `asymmetric actor-critic privileged value shaping student policy approach speed regulation` — this targets the one thing sibling streams can't do. d06 and d11 only see the student's LIDAR; my distinction is the teacher/critic clearance-or-value signal shaping the approach-speed prior upstream. I want prior art on using the privileged value or clearance estimate as a shaping signal for behavior (speed), not just for the critic's advantage.
>
> 3. `anticipatory time-to-collision speed reduction far horizon navigation vs reactive braking` — to confirm the approach-horizon-vs-contact-horizon distinction is a real, named lever in navigation and not just my framing, and to find whatever coefficient-free FORM exists for shaping speed as a function of projected TTC at 1.0-1.5 m rather than at 0.30 m.
>
> I'm deliberately NOT sending you to search generic collision-avoidance reward shaping — batch-2 already falsified the contact-horizon version, and the mechanism proof (84-86% already committed at gate-fire, coefficient-proof) tells me the answer lives upstream at the approach horizon and in the constraint framing, not in more braking. If those three come back with a transferable FORM for the enter-slow-enough-to-stop constraint plus a privileged-value shaping precedent, that's when we'd have enough to design B3.

(kkanbu confidence 0.632; llm_confidence 0.70; not flagged.)

## Search terms used
1. "braking-distance-constrained velocity control barrier function fixed deceleration limit reachability navigation"
2. "asymmetric actor-critic privileged value shaping student policy approach speed regulation navigation"
3. "anticipatory time-to-collision speed reduction far horizon navigation versus reactive braking"

## Findings

### Term 1: braking-distance / stopping-distance CBF under a fixed decel limit  — **LOAD-BEARING HIT**
- [Zhao/Jankovic-style, arXiv:2412.12926 2024] "Prediction-Based Control Barrier Functions for Input-Constrained Safety-Critical Systems" — **encodes the exact enter-slow-enough-to-stop form.** Basic CBF `h = z − α_s·v` FAILS under input constraints (can't decelerate fast enough once active). Their fix builds stopping distance into the barrier: `h = z − α_s·v − (1/2)(v_f − v)² / (c_d·g)`, where `c_d` = max deceleration. This subtracts from the safe distance `z` the extra distance needed to brake from current `v` down to the obstacle's speed `v_f` given the decel ceiling. The generalized "prediction term δh" **shifts the activation horizon BACKWARD from the boundary** so the constraint is feasible under input limits — i.e. it acts at the APPROACH horizon, not at contact. URL: https://arxiv.org/html/2412.12926
- [Sun et al., arXiv:2503.00606v2 2025] "Dynamic Collision Avoidance Using Velocity-Obstacle-Based Control Barrier Functions (VOCBF)" — constrains the robot to select velocities OUTSIDE the velocity-obstacle cone (v_Ri ∉ VO). Operates in VELOCITY space (relative degree 1), sidestepping the HOCBF machinery distance-based braking needs. Different flavor: excludes unsafe velocities rather than a scalar stop-distance law, but same spirit — a velocity-space feasibility set that incorporates obstacle velocity. URL: https://arxiv.org/html/2503.00606v2
- Context (search summary, not fetched): "Safe sets include only states where constrained deceleration before hitting a boundary is possible"; "Risk-Aware Adaptive Margins compute time-varying buffers from relative velocity + robot braking capability"; unification with Hamilton-Jacobi reachability. (ResearchGate 372124315; Berkeley Zeng dissertation.)

### Term 2: privileged critic/teacher value → shaping student approach behavior  — **IMPORTANT CAUTION + one usable path**
- [arXiv:2509.26000 2025] "Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access" — **CAUTION**: standard asymmetric AC (this included) uses privileged signals ONLY to reduce critic-value-estimate variance, giving unbiased policy gradients. It has **no mechanism to directly shape actor BEHAVIOR (speed/approach)**; the actor never accesses privileged info at train or deploy. This EXPLAINS B2's finding that the privileged-critic nudge (~0.014 m/s) was too weak — critic-advantage is an indirect, gradient-only channel that goal-reaching out-competes on the speed Pareto. URL: https://arxiv.org/html/2509.26000v1
- USABLE PATH (search summary): a separate line uses a **self-distillation representation loss between the critic's (privileged) encoder and the actor's (student) encoder** so the actor's partial-obs encoder RECOVERS privileged clearance info. That is the mechanism by which privileged clearance could actually reach the actor's behavior — an explicit aux/distillation channel, NOT the critic advantage. (KiVi, arXiv:2509.23650, "safe egocentric legged locomotion"; PALo 2503.04462 context.)

### Term 3: anticipatory far-horizon speed reduction vs reactive braking
- [arXiv:2402.03893 2024] "Prediction Horizon Requirements for Automated Driving: Optimizing Safety, Comfort, and Efficiency" — WebFetch failed (binary PDF); from search summary: a minimum planning horizon of **0.8 s** avoids all collisions in one scenario, 1.2 s and 1.6 s in others; longer horizons maximize the share of COMFORTABLE (non-emergency) braking (93.6% at 10 s). Confirms: earlier/anticipatory speed reduction reduces the required deceleration vs late reactive braking. URL: https://arxiv.org/pdf/2402.03893
- [ALAN, arXiv:1710.04296] and general refs confirm the reactive-vs-anticipatory taxonomy: reactive methods only react when "sufficiently close" → oscillations/local minima and per-scenario force tuning; anticipatory methods extrapolate current velocities to predict and pre-empt collisions. URL: https://arxiv.org/pdf/1710.04296
- [arXiv:2409.11962 (already cited in B2 report)] "Reactive Collision Avoidance for Safe Agile Navigation" — named the charge-through mechanism (actuation lag > control horizon) B2 could not actuate; re-surfaced here as the reactive baseline the approach-horizon prior should beat.

## Interpretation
Term 1 returned a directly transferable FORM: the braking-distance CBF `h = z − α_s·v − ½(v_f−v)²/(c_d·g)` IS the "enter-slow-enough-to-stop given fixed decel `c_d`" constraint, and the prediction-based variant explicitly moves activation to the approach horizon — exactly the B3 thesis, and it hands us a principled `c_d` (the measured frozen-loco decel ceiling ~1.64 m/s²) to parameterize the approach-speed prior instead of a swept blind scalar. Term 2 delivered a crucial caution: the ordinary asymmetric/privileged CRITIC channel is gradient-only and cannot shape behavior (this is WHY B2's critic nudge was inert) — to make the privileged clearance actually bend the student's approach speed, B3 needs an EXPLICIT channel (privileged-clearance reward-shaping potential, or a critic→actor clearance-distillation aux term), not more critic advantage. Term 3 confirms the approach-vs-contact horizon is a real, named lever with concrete horizon numbers.
