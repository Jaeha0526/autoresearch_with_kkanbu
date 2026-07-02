# Iteration 1 — Stream `pil_trajectory`, Batch 2

## ENOUGH (kkanbu closing statement)

kkanbu (profile=scientist, learn=False, session 01677edb-8077-4817-b56f-166e1823b53c)
returned the literal token **ENOUGH** on turn 1. Verbatim:

> ENOUGH. The mechanism analysis already isolates the failure cleanly enough that I
> don't need more field grounding to commit the lever — and that matters to me, because
> a score I can't explain mechanistically isn't a real result. Here the story IS
> explained: the premature-release fingerprint (deflection decaying while the obstacle
> is still closing in the 1.5->0.7m window, firing in ~61-64% of collisions vs ~28-32%
> of successes) is a clean spatial closed-loop deficit, not memorylessness. That's
> exactly the kind of anomaly I refuse to file away neatly, and it points at one physical
> re-commitment mechanism. So I commit to the single-axis lever: a clearance-gated
> pure-pursuit lookahead — the lookahead distance shrinks (or hard-floors) as a function
> of nearest-LIDAR clearance, so the controller physically cannot re-commit to
> goal-bearing while an obstacle is still closing inside the <1m window. That's the
> cleanest isolation: it lives entirely in the trajectory->velocity conversion, touches
> none of the immutables, and tests the re-commitment hypothesis directly rather than
> dressing it up as added memory.
>
> If you still want to ground the exact functional form before we pin it, I'd run at
> most these three — but only to refine the gate, not to decide the direction:
> (1) "adaptive lookahead pure pursuit obstacle clearance gated", (2) "collision-aware
> pure pursuit path tracking close-range deceleration", (3) "waypoint following
> goal-bearing recommitment premature avoidance release". The thing I care about: keep
> it a single swept axis (the clearance->lookahead mapping), and the falsifier is whether
> the dense tier d0.16 genuinely lifts WITHOUT giving back the mid-density threading gain
> — because if it just slides the competence window again, like k=1 did, that's a
> coverage shift, not the spatial-horizon fix I'm claiming.

(graph confidence 0.74, llm_confidence 0.78, flagged=false)

**Committed B2 lever**: single-axis **clearance-gated pure-pursuit lookahead** — lookahead
distance shrinks/hard-floors as a function of nearest-LIDAR clearance, gating the
trajectory->velocity conversion. Falsifier: d0.16 dense tier lifts WITHOUT surrendering
the mid-density (d0.04/d0.08) threading gain (else it is a coverage shift like k=1, not a
spatial-horizon fix).

## Search terms used

kkanbu explicitly invited (but did not require) up to 3 grounding searches to refine the
gate's functional form. I ran all three (WebSearch summaries only — WebFetch unavailable
in this harness):

1. "adaptive lookahead pure pursuit obstacle clearance gated path tracking"
2. "collision-aware pure pursuit path tracking close-range deceleration obstacle"
3. "waypoint following goal-bearing recommitment premature avoidance release reactive navigation"

## Findings

### Term 1: "adaptive lookahead pure pursuit obstacle clearance gated path tracking"
- [Macenski et al. 2023] "Regulated Pure Pursuit for Robot Path Tracking" — RPP penalizes/regulates speed by proximity-to-obstacle AND path curvature; the canonical published "obstacle-regulated pure pursuit." URL: https://arxiv.org/pdf/2305.20026
- [Nav2 / ros-navigation] "nav2_regulated_pure_pursuit_controller README" — production RPP: cost functions slow the robot near obstacles and on high-curvature path segments. URL: https://github.com/ros-navigation/navigation2/blob/main/nav2_regulated_pure_pursuit_controller/README.md
- [Autonomous Racing 2021] "Adaptive Lookahead Pure-Pursuit for Autonomous Racing" — shorter lookahead = aggressive/reactive cornering but instability on straights; longer = smoother but cuts corners. Confirms lookahead is THE single steering-reactivity knob. URL: https://arxiv.org/pdf/2111.08873
- [ICAR 2021, ACM] "Adaptive Look-ahead distance for Pure Pursuit Controller with Deep RL" — lookahead distance learned/adapted online as a control axis. URL: https://dl.acm.org/doi/10.1145/3478586.3478600
- [Coulter 1992, CMU RI] "Implementation of the Pure Pursuit Path Tracking Algorithm" — original PP; lookahead is the sole tuning parameter trading reactivity vs smoothness. URL: https://www.ri.cmu.edu/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf

### Term 2: "collision-aware pure pursuit path tracking close-range deceleration obstacle"
- [Macenski et al. 2023, Autonomous Robots] "Regulated Pure Pursuit for Robot Path Tracking" — velocity automatically lowered in proximity to obstacles, halted to avoid imminent collision; slows sharp turns into partially-observable space to cut collision likelihood. URL: https://ar5iv.labs.arxiv.org/html/2305.20026
- [Nav2 docs] "Regulated Pure Pursuit — Nav2 documentation" — forward-simulates the current velocity command for collisions (footprint projected forward to carrot distance), stops on predicted collision; speed scaled down by obstacle proximity. URL: https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html
- [Black Coffee Robotics] "Vector Pursuit vs Pure Pursuit ROS2 comparison" — practitioner comparison of pursuit-controller reactivity/safety tradeoffs. URL: https://www.blackcoffeerobotics.com/blog/vector-pursuit-vs-pure-pursuit-ros2-controller-plugins
- INTERPRETIVE NOTE: published RPP regulates *velocity* (speed) by proximity, NOT the *lookahead distance* directly. kkanbu's committed lever applies the same proximity-gating PRINCIPLE to the lookahead axis (the steering-reactivity knob that controls re-commitment timing). RPP is the closest published precedent for proximity-gating; the adaptive-lookahead racing papers validate lookahead as the steering axis. B2 = their intersection: clearance-gated *lookahead*.

### Term 3: "waypoint following goal-bearing recommitment premature avoidance release reactive navigation"
- [Liu et al., Academia Sinica] "Waypoint Navigation with Limit Cycle Avoidance for Mobile Robots" — switches orientation control from reactive GOAL-DIRECTED to opportunistic GOAL-REPULSIVE upon detecting a limit cycle; a close analogue of the premature-release / re-commitment-to-goal failure (the system over-commits to goal-bearing and must be gated off it). URL: https://homepage.iis.sinica.edu.tw/papers/liu/18176-F.pdf
- [arXiv 2506.20311] "Real-Time Obstacle Avoidance Algorithms for Unmanned Aerial and Ground Vehicles" — survey of reactive local-avoidance control rules for dynamic obstacles. URL: https://arxiv.org/pdf/2506.20311
- No paper directly naming "premature avoidance release" surfaced — it is the project's own diagnostic term; the closest published framing is goal-directed↔goal-repulsive gating (Liu et al.).

## Interpretation (1-3 sentences)
kkanbu committed turn-1 (ENOUGH) to a single-axis **clearance-gated pure-pursuit lookahead**
that lives entirely in the trajectory->velocity conversion and touches no immutable. The
literature validates both halves: lookahead is the canonical single steering-reactivity
knob (adaptive-lookahead racing, Coulter 1992), and proximity-gating of pursuit reactivity
is published practice (Regulated Pure Pursuit, Nav2) — though RPP gates *velocity* whereas
B2 gates *lookahead*, the closest precedent rather than an exact match. The decisive
falsifier kkanbu set: d0.16 must lift WITHOUT surrendering the mid-density gain, else it is
a coverage shift (like k=1), not the claimed spatial-horizon fix.
