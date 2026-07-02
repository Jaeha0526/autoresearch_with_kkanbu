# Iteration 3 — Stream `d11`, Batch 2 (fresh, resolved-champion)

## Search rationale

Iterations 1-2 (written Jun 29 against an UNRESOLVED champion) already landed on the
correct §5-legal levers — collision-penalty coefficient and forward-speed cap — plus
the over-caution/freezing failure mode and a gamma fallback; that technical content is
still valid and stream-appropriate. What changed: the champion is now CONFIRMED =
privileged_rl-B2's `goal_progress×2` recipe (composite 88.80, CI [87.22,89.72]; δ0.16
success 77.33%; **0% timeouts across all 18 cells** ⇒ residual ~23% OOD failure is
collision-dominated). Three resolved-champion specifics were NOT probed before and
directly govern how to SIZE the single knob:
(1) the champion's **0% timeouts** means it currently sits FAR from the over-caution
    wall — there is headroom to raise the collision penalty / lower the speed cap
    before freezing appears (re-sizes iter-1/2's "modest step" caution);
(2) the secondary knob **PPO `entropy_cost`** was never searched — need its documented
    effect on collision-safe exploration;
(3) `goal_progress` was DOUBLED (50→100) in the champion, so the effective
    collision:progress RATIO shifted — the collision penalty is now RELATIVELY weaker,
    which is field-relevant to how big a collision-coefficient raise is warranted.

## Search terms used
1. "PPO entropy coefficient effect on collision avoidance exploration safety robot navigation"
2. "collision penalty relative to goal reward ratio balance reinforcement learning navigation obstacle avoidance"
3. "quadruped legged robot reduce commanded velocity dense obstacles collision avoidance reinforcement learning"

## Findings

### Term 1: PPO entropy_cost as a secondary collision-safety knob
- [Nature Sci. Reports 2025, s41598-025-27702-6] "Reward design and hyperparameter
  tuning for generalizable deep RL agents in autonomous racing" — treats entropy
  (they use 0.01) as a joint generalization knob alongside reward shape; entropy
  coefficient influences whether the policy over-fits training tracks vs generalizes.
  URL: https://www.nature.com/articles/s41598-025-27702-6
- [arXiv 2405.16266] "Deep RL with Enhanced PPO for Safe Mobile Robot Navigation" —
  synergistically integrates Beta action distribution + advantage normalization +
  **policy entropy** to improve policy-optimization capability and convergence for
  collision avoidance; entropy is used as a lever on the exploration side of safe
  navigation. URL: https://arxiv.org/html/2405.16266v1
- [AWS DeepRacer / PPO practitioner reports, via search synthesis] adjusting the
  entropy coefficient directly changes agent reactivity under unpredictable positions;
  adaptive-entropy schemes self-attenuate exploration as the policy converges.
- Interpretation: `entropy_cost` acts on collision safety INDIRECTLY (via exploration
  breadth / policy sharpness), more diffuse than the direct collision-geometry levers.
  A LOWER entropy_cost sharpens the converged policy (less residual random action into
  gaps) but risks premature convergence; a HIGHER one broadens exploration. This is a
  legitimate single-knob fallback but weaker-signal than collision-coeff / speed-cap.

### Term 2: collision-penalty ⇄ goal-reward RATIO (champion doubled goal_progress)
- [Preprints.org 202510.2185 / MDPI JMSE 13(12):2233, Hassani et al. 2025] "Navigating
  the Trade-Offs" — systematically varying PPO reward weights maps the safety⇄mission-
  time frontier: BALANCED weights → >98% success; DISPROPORTIONATE obstacle penalty →
  over-caution collapse (~22%). Confirms an INTERIOR optimum in the collision:goal ratio.
  URL: https://www.preprints.org/manuscript/202510.2185
- [search synthesis of practical ratios] real systems keep collision penalty and goal
  reward as the two DOMINANT terms and set their RATIO deliberately (examples span
  +1000 goal / −500 collision ≈ 2:1, down to 0.4 goal-weight / 0.1 collision-weight).
  Key design rule cited: both must dominate the shaping terms so the policy optimizes
  task-level behavior, not short-term shaping. URL (frontier study):
  https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1598380/full
- Interpretation (champion-specific): the champion runs `collision=-10` against a NOW-
  DOUBLED `goal_progress=100` (was 50). Doubling progress WITHOUT touching collision
  shifted the ratio toward progress/speed — consistent with the observed residual being
  collision-dominated. This is direct support for RAISING the collision coefficient to
  restore the safety side of the ratio; and it gives the brainstormer a principled sizing
  anchor (roughly re-balance against the doubled progress term, staying interior).

### Term 3: commanded-velocity reduction in dense clutter (legged/quadruped, champion=Go1)
- [Hierarchical RL for Quadrupedal Robots, MDPI Sensors 25(5):1565 / PMC11902496] —
  explicit result: INCREASING the obstacle-avoidance weight "significantly improved safe
  navigation but at the cost of slightly slower task completion"; DECREASING it gave more
  direct paths but HIGHER collision rates. Exactly the d11 speed⇄safety trade, on a
  quadruped. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11902496/
- [He et al. 2024, "Agile But Safe" (ABS), arXiv 2401.17583] — earlier learning-based
  legged nav BOUNDED velocity commands at <1.0 m/s to guarantee safety; ABS lifts this
  via a learned reach-avoid recovery policy. Confirms the field norm that a ~1 m/s (here
  0.75 m/s vx) cap is the classic safety lever, and that lowering the cap is the
  conservative default when a learned safety mechanism is absent. WebFetch of the PDF
  returned image-only binary; abstract-page WebFetch confirmed the "<1.0 m/s conservative
  baseline vs high-speed collision-free" framing. URL: https://arxiv.org/abs/2401.17583
- Interpretation: for a Go1 PPO champion with NO learned safety filter, LOWERING the
  0.75 m/s forward-speed cap is the most mechanism-direct single knob to enlarge the
  reaction margin / shorten stopping distance in clutter — and the quadruple study
  quantifies its downside as "slightly slower completion" (throughput), NOT a collision
  regression, matching the champion's 0% timeouts (freezing headroom exists).

## WebFetch note
- arXiv 2401.17583 PDF → image-only binary, no text extracted (used abstract page instead).
- arXiv 2401.17583 ABS abstract page → confirmed the "<1.0 m/s conservative baseline"
  velocity-safety framing.
- arXiv 2405.16266 (Enhanced-PPO) → HTML fetched; confirmed entropy is used as a
  safe-navigation lever but gives no numeric collision:goal ratio.

## Interpretation (1-3 sentences)
The resolved champion's 0% timeouts confirm it sits well INSIDE the interior optimum with
freezing headroom, so a raise of the `collision` coefficient (to re-balance against the
now-DOUBLED `goal_progress=100`) and/or a LOWERING of the 0.75 m/s vx cap are both
mechanism-direct, field-supported single knobs whose documented cost is throughput/mission-
time, not a collision or timeout regression. `entropy_cost` remains a legal but diffuse
secondary fallback.

## ENOUGH
Reason: the two primary §5-legal knobs and the entropy fallback now each have field-grounded
DIRECTION + SIZING + failure-mode guidance under the RESOLVED champion (0% timeout headroom,
doubled-progress ratio); the brainstormer has enough to propose the slot. Stopping at
iteration 3.
