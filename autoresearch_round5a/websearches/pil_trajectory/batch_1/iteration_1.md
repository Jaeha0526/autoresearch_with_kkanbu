# Iteration 1 — Stream `pil_trajectory`, Batch 1

## ENOUGH (kkanbu closing statement)

kkanbu replied with the literal token `ENOUGH` at the top of turn 1. Verbatim answer:

> ENOUGH — because the mechanism is already legible to me, and that's the bar I
> actually care about. A score I can't explain mechanistically isn't a real result,
> and here I think I can explain it. The MAF/oscillation case study is the tell: in
> dense symmetric clutter, a memoryless trajectory policy produces an ambiguous
> left/right commit, LIDAR doesn't change while stationary, and noise flips the
> decision. That's not a coverage problem, it's a commitment problem — and the
> historically-confirmed fix was appending action history. So my default experiment
> slot is action_history_len k>0 (start k=1, maybe k=2) as the cheapest lever that
> directly attacks the dominant failure tier (0.08/0.12/0.16), where the weighted
> score actually lives. I'd pair it with a lookahead_index sweep, because lookahead
> is the smoothness-vs-reactivity knob in clutter and it interacts with the same
> oscillation mechanism — chasing a nearer waypoint is itself a kind of
> reactivity/commitment trade. I'd hold trajectory_scale, the core MLP, and
> everything else fixed, which is exactly my methodology: isolate the
> training-scheme/observation lever so any surviving gain is genuinely attributable.
>
> If you still want search terms to ground this against published mechanism rather
> than just my read, run: (1) 'action history observation behavior cloning
> navigation oscillation symmetric obstacle', (2) 'pure pursuit lookahead distance
> tuning cluttered obstacle avoidance smoothness reactivity', (3) 'waypoint vs
> velocity action representation imitation learning local planner dense'. But I'd
> flag the open question I most want answered before I overclaim: why trajectory
> mode underperforms velocity mode at high density despite richer actions. That
> anomaly is where the inspiration probably lives, and I don't want to file it away
> too neatly — if action history doesn't recover the dense tiers, that resistance is
> the real signal to chase.

Per protocol §3.2.3, ENOUGH at the top stops the kkanbu loop (1 kkanbu turn total).
kkanbu additionally handed three grounding search terms; I ran those once (no further
kkanbu turn) to give the brainstormer verified published citations rather than only
kkanbu's read. Findings below.

## Search terms used (grounding run requested by kkanbu)
1. "action history observation behavior cloning navigation oscillation symmetric obstacle avoidance"
2. "pure pursuit lookahead distance tuning cluttered obstacle avoidance smoothness reactivity"
3. "waypoint versus velocity action representation imitation learning local planner dense obstacles"

## Findings

### Term 1: "action history observation behavior cloning navigation oscillation symmetric obstacle"
- [Anonymous 2025] "History-Augmented Vision-Language Models for Frontier-Based Zero-Shot Object Navigation" — names the exact failure: a memoryless policy facing ambiguous choices "repeatedly suggests contradictory actions, causing the agent to get stuck (decision paralysis / oscillation)"; the fix is an action-history module feeding the last N actions into the decision. Directly corroborates the MAF/oscillation diagnosis and the action-history remedy. URL: https://arxiv.org/pdf/2506.16623
- [Journal of Neurophysiology 2002] "Controlling the Statistics of Action: Obstacle Avoidance" — humans produce *asymmetric* paths around a symmetrically-placed obstacle, i.e. biological policies break left/right symmetry rather than oscillate. Supports the idea that a built-in commitment/symmetry-breaking bias helps. URL: https://journals.physiology.org/doi/full/10.1152/jn.2002.87.5.2434

### Term 2: "pure pursuit lookahead distance tuning cluttered obstacle avoidance smoothness reactivity"
- [Nav2 / ROS] "Regulated Pure Pursuit Controller (Nav2 docs)" — pure pursuit's single tuning knob is lookahead distance ("handles steering aggressiveness"); larger lookahead = smoother but less reactive, smaller = more reactive but more oscillatory. Regulated PP adds heuristics that slow the robot in proximity to obstacles and scale the lookahead point by velocity for stability. Grounds lookahead_index as the smoothness-vs-reactivity lever and suggests a velocity-/clutter-regulated lookahead. URL: https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html
- [ICAR 2021] "Adaptive Look-ahead distance for Pure Pursuit Controller with Deep Reinforcement Learning" — shows the lookahead is "very sensitive" and that a learned/adaptive lookahead (vs a fixed one) improves tracking stability across speeds/curvatures. Motivates sweeping lookahead_index rather than inheriting B0's single value. URL: https://dl.acm.org/doi/10.1145/3478586.3478600

### Term 3: "waypoint vs velocity action representation imitation learning local planner dense"
- [Anonymous 2024] "What's the Move? Hybrid Imitation Learning via Salient Points (Sphinx)" — IL policies benefit from a HYBRID action space: low-frequency sparse waypoints for long-range motion, but high-frequency dense per-timestep actions "when precision or reactivity is required." Implies pure-waypoint output may be exactly what costs reactivity in dense clutter — a published mechanism for why trajectory mode can underperform velocity mode. URL: https://arxiv.org/html/2412.05426v1
- [Kim et al. 2022, RA-L] "Learning Forward Dynamics Model and Informed Trajectory Sampler for Safe Quadruped Navigation" — quadruped-specific: samples/evaluates candidate trajectories with a learned forward dynamics model for safe dense-forest navigation, i.e. trajectory actions need an explicit feasibility/selection step to be safe in clutter. Context for why raw waypoint regression alone can fail at high density. URL: https://arxiv.org/pdf/2204.08647

(WebFetch deepening was attempted on the Nav2 doc and the Sphinx paper but both were
redirected to context-mode tools not loaded in this harness; 0 successful WebFetch
calls. Findings above are from WebSearch result summaries with verified URLs — no
fabrication.)

## Interpretation (1-3 sentences)

Published mechanism corroborates kkanbu's read on two fronts: (a) action history is a
recognized cure for memoryless decision-oscillation under perceptual symmetry, and (b)
lookahead distance is *the* smoothness-vs-reactivity knob and is "very sensitive,"
supporting a lookahead_index sweep. The deeper anomaly kkanbu flagged — trajectory
underperforming velocity at high density — has a literature analogue: pure-waypoint
action spaces sacrifice the per-timestep reactivity that dense clutter demands (Sphinx
hybrid-action finding), which is the signal to chase if action-history alone doesn't
recover the dense tiers.
