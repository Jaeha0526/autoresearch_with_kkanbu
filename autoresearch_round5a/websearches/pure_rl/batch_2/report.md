# Websearch Report — Stream `pure_rl`, Batch 2

**Stream**: pure_rl
**Batch**: 2
**Total iterations**: 2 (iter 1 = search; iter 2 = kkanbu ENOUGH, no searches)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 4 (3 succeeded: arXiv 2401.05629, 2309.01898v3, 2408.14183v1; 1 returned HTTP 403: MDPI 2077-1312/13/12/2233 — kept at WebSearch-summary fidelity, flagged inline, not fabricated)
**Cap hit**: no (loop closed by kkanbu ENOUGH at iteration 2, well under the 5-iteration cap)
**kkanbu unreachable events**: 0

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 terms; he flagged term 2 as the genuine gap, "run it first if you only run one"):
- "time-to-collision reward shaping reinforcement learning navigation"
- "deceleration budget / actuation-limited control barrier function bounded braking legged locomotion safety" (his priority)
- "avoiding conservative global slowdown reward shaping collision avoidance Pareto"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: expected collision TIME represents collision risk better than distance-to-obstacle (TTC-force / Tfresh); a distance-only baseline's own authors note distance "doesn't capture collision urgency ... relative velocity matters more" — the precise B1 delta0.16 mechanism. [cite: https://dl.acm.org/doi/abs/10.5555/3545946.3598797 ; https://arxiv.org/html/2408.14183v1]
- Term 2 (priority) → [see iteration_1.md](iteration_1.md)
  - Key finding: the Collision-Cone CBF (C3BF) gates safety on the RELATIVE/CLOSING velocity (barrier built on <p_rel,v_rel>), gives u*=0 when the margin holds (minimal intervention, no needless braking), and runs as a filter atop a reference/frozen controller — the literature's cleanest closing-speed-gated, non-over-conservative form. [cite: https://arxiv.org/html/2309.01898v3]
  - Key finding: the limited-actuation CBF bakes the actuation bound into the invariance condition (max over admissible-control polyhedron U) so commanded decel stays absorbable by construction; a single discount gamma tunes conservatism. [cite: https://arxiv.org/html/2401.05629]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: a heavier collision/safety penalty buys safety at the cost of completion time (maritime PPO weight-sweep Pareto) — the global-slowdown degenerate the two-sided falsifier guards; SAFER (2022) shows an imminent-collision signal used to reduce activation WITHOUT stop-and-go collapse. [cite: https://www.mdpi.com/2077-1312/13/12/2233 ; https://arxiv.org/html/2209.11789]

### Turn 2 — kkanbu ENOUGH
**kkanbu decided**: enough field context. The load-bearing find is C3BF's collision-cone gate
(u*=0 when closing speed isn't pointed into the cone) — it is the mirror-image guard against the
global-slowdown trap BUILT INTO the reward form, not bolted on as a falsifier afterthought. Steer
the brainstormer to: (1) shape the single coefficient on a **closing-velocity-direction-gated
inverse-TTC** term, NOT a distance gate; (2) treat the cone-gate as the structural guard against
over-braking; (3) borrow the actuation-limited CBF's gamma story for capping commanded decel to
an absorbable budget, but PILOT the coefficient magnitude with a small sweep (no literature
constant); (4) keep the two-sided falsifier strict and non-negotiable (delta0.16 >= +4pp WITHOUT
delta0.12 giveback AND no delta0.01-0.08 regression). Verbatim in [iteration_2.md](iteration_2.md).
(kkanbu graph-confidence 0.678; he flagged the batch-2 specifics as values-consistent
extrapolation, not a stored stance — noted in iteration_2.md.)

## Citations summary
- [Zhai et al. 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach (Tfresh)" — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — used in: iteration_1 Term 1 (search-summary; ACM paywall)
- [Goswami et al. 2023] "Safe Legged Locomotion using Collision Cone Control Barrier Functions (C3BF)" — https://arxiv.org/html/2309.01898v3 — used in: iteration_1 Term 2 (DEEP FETCH) — load-bearing find
- [So, Fan et al. 2024] "Learning Performance-oriented Control Barrier Functions Under Complex Safety Constraints and Limited Actuation" — https://arxiv.org/html/2401.05629 — used in: iteration_1 Term 2 (DEEP FETCH)
- [Lee et al. 2024] "Robot Navigation with Entity-Based Collision Avoidance using Deep RL (EB-CADRL)" — https://arxiv.org/html/2408.14183v1 — used in: iteration_1 Term 1 (DEEP FETCH; negative control)
- [Csomay-Shanklin et al. 2020] "Multi-Layered Safety for Legged Robots via CBFs and MPC" — https://arxiv.org/pdf/2011.00032 — used in: iteration_1 Term 2 (search-summary)
- ["Braking within Barriers: ... Input-Constrained Vehicles via the Backup Set Method" 2025] — https://arxiv.org/html/2510.15797 — used in: iteration_1 Term 2 (search-summary)
- [MDPI Maritime 2025] "Navigating the Trade-Offs: Quantitative Analysis of RL Reward Functions for Maritime Collision Avoidance" — https://www.mdpi.com/2077-1312/13/12/2233 — used in: iteration_1 Terms 1 & 3 (search-summary; 403 on deep fetch)
- [SAFER 2022] "Safe Collision Avoidance using Focused and Efficient Trajectory Search with RL" — https://arxiv.org/html/2209.11789 — used in: iteration_1 Term 3 (search-summary)
- [Okada et al. 2021] "Reward Shaping with Subgoals for Social Navigation" — https://arxiv.org/pdf/2104.06410 — used in: iteration_1 Term 3 (search-summary)
- [Hilleli & El-Yaniv 2024] "RUMOR: RL for Understanding a Model of the Real World for Navigation in Dynamic Environments" — https://arxiv.org/pdf/2404.16672 — used in: iteration_1 Term 1 (search-summary)

## Dead ends
- MDPI maritime trade-off page (2077-1312/13/12/2233) returned HTTP 403 on WebFetch; its Pareto/global-slowdown finding is retained at WebSearch-summary fidelity only (flagged, not fabricated). It appears under both term 1 and term 3 because the search engine surfaced it for both.
- EB-CADRL (2408.14183) was a useful NEGATIVE result, not a dead end: it is distance-based (no TTC), and its own authors articulate why distance under-reacts to closing speed — it strengthens, rather than supplies, the inverse-TTC case.

## For the brainstormer
- **Use a closing-velocity-direction GATE, not a distance gate.** The single most actionable
  transfer is the Collision-Cone CBF form (C3BF, arXiv 2309.01898): build the penalty on the
  *relative/closing velocity* and fire it ONLY when the approach vector points "into the cone"
  (toward an obstacle). This directly targets B1's measured delta0.16 mechanism (positive vx
  carried into point-blank contact) that a distance-gated brake under-reacts to.
- **The gate IS the over-braking guard — by construction.** C3BF gives zero intervention when the
  margin is satisfied (u*=0). A closing-speed-direction gate therefore does not fire at low
  density / open field, structurally protecting the delta0.01-0.08 bands the two-sided falsifier
  watches. Argue the slot's safety against the global-slowdown Pareto (maritime PPO sweep; SAFER's
  no-stop-and-go) using this property, not just as a post-hoc falsifier.
- **Cap commanded decel to an absorbable budget; carry a fall-rate guard.** The limited-actuation
  CBF (arXiv 2401.05629) bounds control to the admissible set up front (gamma tunes conservatism);
  pair with the CBF+MPC stability coupling (arXiv 2011.00032) as the rationale for a fall-rate
  guard. This is the direct countermeasure to the sibling d10-B2 failure (blunt closing-speed
  penalty converted collisions into FALLS because the frozen loco controller couldn't absorb the
  commanded decel).
- **Pilot the coefficient magnitude — there is no literature constant.** kkanbu's explicit
  instruction: keep it a single scalar (one-axis attribution discipline) but treat its magnitude
  as something to calibrate with a small sweep, since the field gives a FORM (inverse-TTC,
  cone-gated) but no transferable coefficient value.
- **Keep the two-sided falsifier strict and non-negotiable** (kkanbu, verbatim): delta0.16 must
  rise >= ~+4pp WITHOUT giving back delta0.12, AND no regression across delta0.01-0.08. This is the
  same discipline that caught B1's window-slide; it is what separates a real density-invariant lift
  from incidental over-braking coverage.
- **Reward risk signal: TTC/closing-speed beats distance** (Tfresh, AAMAS 2023; EB-CADRL negative
  control) — confirms the inverse-TTC functional choice over the distance-gated brake B1 inherited.
