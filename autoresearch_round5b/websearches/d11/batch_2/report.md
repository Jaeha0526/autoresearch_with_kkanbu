# Websearch Report — Stream `d11`, Batch 2

**Stream**: d11
**Batch**: 2
**Total iterations**: 3
**Total WebSearch calls**: 9 (3 per iteration × 3 iterations)
**Total WebFetch calls**: 3 (all in iteration 3; iterations 1-2 hit the MDPI/Nature 403 gate and used WebSearch summaries)
**Cap hit**: no (stopped at iteration 3 of 5; ENOUGH declared)

> **Note on provenance.** `iteration_1.md`/`iteration_2.md` were written Jun 29 against an
> UNRESOLVED champion (they hedged "likely RL champion"). Their SEARCHES nonetheless landed on
> exactly the correct §5-legal levers for the now-confirmed privileged_rl-B2 champion, so their
> technical findings are carried forward here. `iteration_3.md` (fresh) re-grounds everything in
> the resolved champion. This report supersedes the stale Jun 29 report.md entirely.

## Resolved target (for grounding)

Champion = **privileged_rl-B2 `goal_progress×2` recipe** (config
`configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`): `collision=-10`,
`goal_progress=50→100` (doubled), `goal_reached=250`, `fall=-50`,
`max_velocity=[1.5, 0.8, 1.2]` (vx cap ~0.75 m/s effective per B1 note), asymmetric
actor-critic, PPO `entropy_cost` secondary. 3-seed composite **88.80**, CI **[87.22, 89.72]**;
δ0.16 success **77.33%**; **0% timeouts** in all 18 cells ⇒ OOD residual (~23%) is
collision-GEOMETRY dominated. d11-B2 lever: tune ONE existing hyperparameter that shapes the
speed-in-clutter / collision-avoidance control law — RAISE `collision` and/or LOWER the vx cap;
secondary `entropy_cost`. Redundancy guards: NOT a new braking/clearance term (d10-B2), NOT the
`goal_progress` lever (privileged_rl-B2).

## Search trace

### Turn 1 (iteration_1.md) — the two primary levers exist and have interior optima
**Terms chosen** (probe all three orthogonal knob questions at once):
- collision-penalty weight magnitude vs over-caution (PPO navigation)
- lowering the max forward-speed cap vs collision rate / reaction margin
- reward-coefficient tuning as an OOD-density generalization lever

**Search resolution**:
- Collision-penalty magnitude → [see iteration_1.md]
  - Key finding: PPO reward-weight sweep shows an INTERIOR optimum — balanced weights →
    >98% success, disproportionate obstacle penalty → over-caution collapse to ~22%.
    [cite: https://www.mdpi.com/2077-1312/13/12/2233 ; preprint https://www.preprints.org/manuscript/202510.2185]
- Speed-cap lowering → [see iteration_1.md]
  - Key finding: lower velocity raises time-of-flight / reaction time and increases minimum
    obstacle distance; above a "safety speed limit" reaction time is insufficient to avoid.
    [cite: https://arxiv.org/pdf/2102.08417 ; https://arxiv.org/html/2409.11962v3]
- Reward-coefficient as OOD lever → [see iteration_1.md]
  - Key finding: reward-shape/coefficient balance (not optimizer hypers alone) drives OOD
    density generalization. [cite: https://www.nature.com/articles/s41598-025-27702-6 ;
    https://arxiv.org/pdf/2402.05066]

### Turn 2 (iteration_2.md) — sizing the step: over-caution/freezing, gamma fallback, legged trade
**Terms chosen** (sharpen the dominant RISK to size the knob, test gamma, confirm legged/PPO trade):
- penalty-too-high → agent freezes / timeout / over-conservative
- discount factor gamma as a safety-horizon knob
- forward-velocity reward weight, legged robot, speed vs avoidance (PPO)

**Search resolution**:
- Freezing failure mode → [see iteration_2.md]
  - Key finding: too-high collision penalty enlarges the effective obstacle region and can make
    the agent stay-in-place / fail-fast; penalty scaling helps then REVERSES (interior optimum).
    [cite: https://arxiv.org/pdf/1712.00378 (Pardo 2018, Time Limits in RL)]
- Gamma → [see iteration_2.md]
  - Key finding: higher gamma → longer safety horizon / earlier avoidance but diffuse effect;
    legal fallback, weaker than direct levers. [cite: https://arxiv.org/pdf/2112.12288]
- Legged speed⇄avoidance → [see iteration_2.md]
  - Key finding: "too-small linear velocity → efficiency drops; too-large → safety drops" — the
    speed cap has a low-density efficiency downside, so lower it only modestly.
    [cite: https://arxiv.org/pdf/2301.06512 ; https://link.springer.com/article/10.1007/s44443-025-00357-z]

### Turn 3 (iteration_3.md) — fresh, resolved-champion specifics: entropy, ratio, quadruped trade
**Terms chosen** (three champion-specifics not covered before — secondary `entropy_cost`, the
collision:goal RATIO now `goal_progress` was DOUBLED, quadruped velocity reduction on Go1):
- PPO entropy coefficient effect on collision-safe exploration
- collision-penalty vs goal-reward RATIO balance
- quadruped/legged commanded-velocity reduction in dense clutter

**Search resolution**:
- entropy_cost → [see iteration_3.md]
  - Key finding: entropy is used as a joint generalization / safe-exploration lever in PPO nav,
    but acts DIFFUSELY on collision safety (exploration breadth / policy sharpness).
    [cite: https://www.nature.com/articles/s41598-025-27702-6 ; https://arxiv.org/html/2405.16266v1]
- collision:goal ratio → [see iteration_3.md]
  - Key finding: interior optimum in the RATIO; both terms should dominate shaping; doubling
    `goal_progress` without touching `collision` shifted the ratio toward speed — direct support
    for raising `collision` to re-balance. [cite: https://www.preprints.org/manuscript/202510.2185 ;
    https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1598380/full]
- quadruped velocity reduction → [see iteration_3.md]
  - Key finding: on a quadruped, INCREASING avoidance weight "significantly improved safe
    navigation but at the cost of slightly slower task completion"; legged nav historically
    bounded velocity <1.0 m/s for safety. Cost of the d11 lever is throughput, not collisions.
    [cite: https://pmc.ncbi.nlm.nih.gov/articles/PMC11902496/ ; https://arxiv.org/abs/2401.17583]

## Citations summary
- [Hassani et al. 2025] "Navigating the Trade-Offs: RL Reward Functions for Maritime Collision
  Avoidance" — https://www.mdpi.com/2077-1312/13/12/2233 (preprint
  https://www.preprints.org/manuscript/202510.2185) — iter 1, iter 3
- [USV/COLREG 2020] "COLREG-Compliant Collision Avoidance via DRL" — https://arxiv.org/pdf/2006.09540 — iter 1
- ["Finding the Gap: Neuromorphic Motion Vision in Cluttered Environments"] — https://arxiv.org/pdf/2102.08417 — iter 1
- ["Reactive Collision Avoidance for Safe Agile Navigation"] — https://arxiv.org/html/2409.11962v3 — iter 1
- [Nature Sci. Reports 2025] "Reward design and hyperparameter tuning for generalizable deep RL
  agents in autonomous racing" — https://www.nature.com/articles/s41598-025-27702-6 — iter 1, iter 3
- ["Mobile Robot Exploration Without Maps via OOD Deep RL"] — https://arxiv.org/pdf/2402.05066 — iter 1
- ["Bridging Performance and Generalization in RL for Agile Flight"] — https://arxiv.org/html/2606.27348 — iter 1
- [Pardo et al. 2018] "Time Limits in Reinforcement Learning" — https://arxiv.org/pdf/1712.00378 — iter 2
- [Zhong Hong] "Real-World DRL: 5 Essential Reward Functions" —
  https://medium.com/@zhonghong9998/real-world-drl-5-essential-reward-functions-for-modeling-objectives-and-constraints-e742325d4747 — iter 2
- [Hsu et al. 2021] "Safety and Liveness Guarantees through Reach-Avoid RL" — https://arxiv.org/pdf/2112.12288 — iter 2
- [Milvus AI reference] "How does the discount factor (gamma) affect RL training?" —
  https://milvus.io/ai-quick-reference/how-does-the-discount-factor-gamma-affect-rl-training — iter 2
- [J. King Saud Univ. 2025] "DRL for robust robot navigation in complex and crowded environments" —
  https://link.springer.com/article/10.1007/s44443-025-00357-z — iter 2
- [DRL-VO 2023] velocity-obstacle navigation — https://arxiv.org/pdf/2301.06512 — iter 2
- ["Deep RL with Enhanced PPO for Safe Mobile Robot Navigation"] — https://arxiv.org/html/2405.16266v1 — iter 3
- [Frontiers Mar. Sci. 2025] "Advancing ship automatic navigation strategy with prior knowledge
  and hierarchical penalty" — https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1598380/full — iter 3
- ["Hierarchical RL for Quadrupedal Robots"] (MDPI Sensors 25(5):1565) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11902496/ — iter 3
- [He et al. 2024] "Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion" — https://arxiv.org/abs/2401.17583 — iter 3

## Dead ends
- WebFetch on MDPI / Nature / preprints.org pages → HTTP 403 / auth-redirect (iters 1-2);
  findings rest on WebSearch result summaries, not fabricated detail.
- WebFetch on arXiv 2401.17583 **PDF** → image-only binary, no text (used the abstract page
  instead, which confirmed the "<1.0 m/s conservative baseline" framing).
- Discount-factor gamma → not a dead end but DE-PRIORITIZED: legal single knob, effect on
  collision geometry too diffuse vs the direct collision-coeff / speed-cap levers.

## For the brainstormer
- **Primary knob (mechanism-most-direct): RAISE the existing `collision` coefficient** (from
  −10) to restore the safety side of the ratio. The champion DOUBLED `goal_progress` 50→100
  without touching `collision`, shifting the collision:progress ratio toward speed — consistent
  with the collision-dominated OOD residual. Field studies show an INTERIOR optimum in this ratio
  (balanced → ~98% success; over-penalized → ~22% over-caution collapse), so propose a MODEST
  re-balancing raise, not an aggressive multiplier.
- **Co-primary knob: LOWER the ~0.75 m/s forward-speed cap (`max_velocity` vx)** to enlarge the
  reaction margin / shorten stopping distance in clutter — the classic legged-nav safety lever
  (prior methods bounded <1.0 m/s for safety). Documented cost is throughput / "slightly slower
  completion," NOT a collision or timeout regression.
- **Freezing headroom exists.** The champion has **0% timeouts** in all 18 cells, i.e. it sits
  well inside the interior optimum, away from the over-caution/freezing wall — so a raise/lower
  step has room before the documented failure mode (agent stays-in-place / fails-fast) appears.
  Still monitor δ0.05/δ0.10 (in-distribution) success and any timeout uptick as the over-caution
  signature.
- **`entropy_cost` is the legal secondary fallback**, but its effect on collision safety is
  DIFFUSE (exploration breadth / policy sharpness), weaker-signal than the two direct levers.
- **Pick ONE knob** for the single-hyperparameter tuning (§12.7 / §5-by-negation). Cleanest,
  most mechanism-aligned single proposal: RAISE `collision` OR LOWER vx cap — do not combine into
  a two-knob change, and do not co-tune with any new reward term (that is d10-B2's lever).
- **Redundancy stays clean**: proposes only EXISTING-coefficient tuning; no new braking/clearance
  term (d10-B2), no `goal_progress` change (privileged_rl-B2).
