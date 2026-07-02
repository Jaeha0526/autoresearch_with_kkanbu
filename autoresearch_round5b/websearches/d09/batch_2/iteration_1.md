# Iteration 1 — Stream `d09`, Batch 2

## Search rationale
B1's mechanism analysis pins the failure exactly: a UNIFORM consistency penalty
desensitized LIDAR->steering everywhere, removing open-space oscillation-freezes but
also blunting near-obstacle avoidance. The B2 direction is a STATE-DEPENDENT / gated /
asymmetric version. So iteration 1 probes the canonical field literature on (a) action /
policy smoothness regularization (CAPS family) since our consistency penalty is a
spatial-smoothness analog; (b) whether anyone makes that smoothness CONDITIONAL on state;
(c) Lipschitz-by-region / locally-smooth-but-globally-expressive methods, which is exactly
the "smooth in open space, sensitive near obstacles" shape we need.

## Search terms used
1. "state-dependent smoothness regularization reinforcement learning policy temporal smoothness CAPS"
2. "conditional smoothness regularization policy network smooth in some states sensitive near obstacles"
3. "Lipschitz constrained policy locally smooth control preserve sensitivity safety-critical states"

## Findings

### Term 1: "state-dependent smoothness regularization RL ... CAPS"
- [Mysore et al. 2021] "Regularizing Action Policies for Smooth Control with RL" (CAPS) — the canonical smoothness regularizer: a TEMPORAL term (consecutive actions similar) + a SPATIAL term (nearby states map to nearby actions, s'~N(s,σ)). Our B1 consistency penalty is a density-perturbation analog of the SPATIAL term. URL: https://arxiv.org/abs/2012.06644 ; project http://ai.bu.edu/caps/
- [Grad-CAPS, 2024] "Gradient-based Regularization for Action Smoothness in Robotic Control" — gradient-based extension that "preserves both expressiveness and smoothness," i.e. tries to avoid exactly the over-smoothing/desensitization we hit. URL: https://arxiv.org/pdf/2407.04315
- [2026] "Enhancing Control Policy Smoothness by Aligning Actions with Predictions from Preceding States" — temporal-prediction smoothness variant. URL: https://arxiv.org/html/2601.18479

### Term 2: "conditional smoothness ... smooth in some states sensitive near obstacles"
- [SPReD, 2025] "Uncertainty-Based Smooth Policy Regularisation" — DIRECT HIT. Makes smoothing CONDITIONAL on (aleatoric/epistemic) uncertainty: regularization strength scales INVERSELY with uncertainty, so high-uncertainty/critical regions get LIGHT smoothing (sensitivity preserved) and low-uncertainty regions get STRONG smoothing (stability). Imitation-from-few-demos setting (as few as 10 trajectories), reports reduced over-smoothing vs uniform. URL: https://arxiv.org/pdf/2509.15981
- [Shen et al. 2020] "Deep RL with Robust and Smooth Policy" (SR2L) — smoothness only over a state-neighborhood, robustness framing. URL: http://proceedings.mlr.press/v119/shen20b/shen20b.pdf

### Term 3: "Lipschitz constrained ... preserve sensitivity safety-critical"
- [L2C2, 2022] "Locally Lipschitz Continuous Constraint for Stable & Smooth RL" — DIRECT HIT. Defines a spatio-temporal LOCAL neighborhood per transition; local constraints keep GLOBAL expressiveness (adjacent states may have different Lipschitz constants), avoiding the stationary/unexpressive policy that GLOBAL smoothness forces. Reports it OUTPERFORMED CAPS, "which caused excessive smoothing and policy degradation across all tasks." URL: https://arxiv.org/abs/2202.07152
- [2025] "Safety-Critical Control with Guaranteed Lipschitz Continuity via Filtered CBFs" — CBF-gated input-smoothness; safety filter only where needed. URL: https://arxiv.org/abs/2503.23267
- [2024] "Lipschitz-Regularized Critics ... Robustness Against Transition Dynamics Uncertainty" — Lipschitz on critic not actor. URL: https://arxiv.org/html/2404.13879

## Interpretation
The field has an exact precedent for our B2 plan and an exact name for our B1 failure: a
GLOBAL/uniform smoothness (CAPS-style, or our consistency penalty) over-smooths and degrades
competence; the fix in the literature is to make smoothness STATE-LOCAL (L2C2: per-transition
neighborhood preserves expressiveness; reported to beat CAPS) or STATE-GATED (SPReD: scale
regularization inversely with uncertainty so critical states keep sensitivity). Our proposed
obstacle-PROXIMITY gate is a domain-specific, even simpler instance of this same principle
(geometric gate vs uncertainty/transition gate). This strongly de-risks the B2 gated-penalty arm.
