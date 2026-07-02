# Iteration 2 — Stream `d09`, Batch 5

## kkanbu's request
[verbatim, profile=scientist, learn=False, session c5a6ce4d, turn 2]

"I'll chase two more, not three — I want enough field context to honestly position the
contribution, not to over-collect. My instinct is that sub-question (b) is the load-bearing one:
my B4 finding that the history-dependence WAS the controller's damping low-pass is the thing I'm
claiming is novel, and I won't assert novelty until I've actually looked where a precedent would
live. So:
1. "learned controller frequency response OR low-pass behavior cloning closed-loop stability
augmentation acceptance" — I need to know whether anyone has quantified the damping/low-pass of a
learned BC policy and used it as a gate, because that's exactly my post-hoc invariant gate and I
refuse to claim it's a genuine addition until the absence is verified rather than assumed.
2. "reverse dynamics model implicit feature decorrelation off-manifold recovery imitation" — this
targets sub-question (a). SRA is my closest prior art, and the honest question is whether
reverse-dynamics ALREADY decorrelates history→action implicitly or whether my explicit
clean-relabel route is doing distinct work... what counts is the cheapest reliable route to the
invariant, so I need to know if SRA gets there for free. I'm deliberately dropping the
small-vs-large-noise dosing question (c) — DART already gave me the premise, and I suspect dosing
is a second-order lever, not the operator-level thing my B5 mechanism is actually about."

(graph confidence 0.635; llm_confidence 0.60; not flagged)

## Search terms used
1. "learned controller frequency response low-pass behavior cloning closed-loop stability augmentation acceptance criterion"
2. "reverse dynamics model implicit feature decorrelation off-manifold recovery imitation learning"

## Findings

### Term 1: learned-controller damping / low-pass as a stability gate
- [Yin et al. 2022] "Dissipative Imitation Learning for Robust Dynamic Output Feedback" — enforces
  QSR-DISSIPATIVITY / passivity on the LEARNED controller as a CONVEX TRAINING-TIME constraint so
  the cloned controller preserves the expert's energy-dissipation (damping) property and recovers
  robust closed-loop stability guarantees even with low-fidelity plant models. Per WebFetch: this
  "could function as a behavioral-invariant ACCEPTANCE GATE" — verify the cloned controller maintains
  the expert's dissipativity and reject those that don't. This is the closest control-theoretic
  precedent for the B5 mechanism gate, BUT it is a TRAINING-TIME constraint (and a formal dissipativity
  certificate), NOT a post-hoc empirical g_recent/k_e gate on an augmentation. URL: https://arxiv.org/pdf/2210.00979
  (companion sparse-data variant: https://arxiv.org/pdf/2309.06658)
- [2026] "Tune to Learn: How Controller Gains Shape Robot Policy Learning" (arXiv 2604.02523) —
  finds "behavior cloning benefits from COMPLIANT and OVERDAMPED gain regimes"; gain selection should
  prioritize LEARNABILITY, and "the interplay between learned reactions and control dynamics creates
  effective stiffness, not gains alone." Strong independent corroboration of the B4 mechanism: an
  underdamped/high-gain cloned controller is a known failure regime; overdamped is the stable one.
  Supports framing g_recent (damping) as the property to preserve. URL: https://arxiv.org/abs/2604.02523
- [classical] Dissipativity/passivity-based robust stability lets coarse open-loop IO properties
  certify stability without an accurate model — conceptual backing for an empirical damping gate.

### Term 2: reverse-dynamics implicit decorrelation / off-manifold recovery
- [Wang et al. 2021] "Offline RL with Reverse Model-based Imagination (ROMI)", NeurIPS 2021 — learns a
  REVERSE dynamics model + reverse policy that generates rollouts LEADING TO target goal states inside
  the offline dataset; the conservatism-compatible backbone SRA (2406.12550) builds on. Confirms
  reverse-dynamics "committing-to-manifold" synthesis is an ESTABLISHED route, not novel — so the B5
  operator is well-grounded. URL: https://proceedings.neurips.cc/paper/2021/file/f5e647292cc4e1064968ca62bebe7e47-Paper.pdf
- [2025] "Restoring Noisy Demonstration for Imitation Learning with Diffusion Models" (arXiv 2510.14467)
  — DETECTS displacement and RESTORES demonstrations to the CLEAN manifold, correcting systematic shifts
  conventional IL suffers. An alternative "clean relabel / drift→manifold" generator (diffusion route);
  relevant to driving the synthesized target genuinely toward the manifold-consistent action rather than
  a noisy errors-in-variables label. URL: https://arxiv.org/html/2510.14467v1
- NO retrievable paper explicitly shows reverse-dynamics synthesis IMPLICITLY decorrelating an
  action-history channel from the label. PARTIAL DEAD END on sub-question (a): whether SRA decorrelates
  history→action "for free" is not answered in the literature — it remains an empirical question for B5
  itself (i.e., MEASURE the history→label correlation of the reverse-dynamics-synthesized rows).

## Interpretation (1-3 sentences)
The damping/low-pass gate has a control-theory ANCESTOR (Dissipative IL: enforce/verify expert
dissipativity), and "Tune to Learn" independently confirms BC prefers overdamped controllers — so the
B4 mechanism is well-corroborated and the B5 g_recent/k_e gate is a sensible EMPIRICAL specialization
(prior gates are formal training-time certificates, not post-hoc augmentation-acceptance checks, so the
specific gate is still a contribution). Reverse-dynamics committing-to-manifold synthesis (ROMI→SRA) is
established prior art for the B5 operator; whether it decorrelates history→action implicitly is
unanswered in the literature and should be MEASURED directly in B5 rather than assumed.
