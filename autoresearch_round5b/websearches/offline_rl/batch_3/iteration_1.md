# Iteration 1 — Stream `offline_rl`, Batch 3

## Search rationale
B2's decisive diagnostic is a CRITIC/VALUE bootstrap divergence: q_mean/v_mean blow
up in lockstep with sign-flips and TD-loss spikes >1000, universal across all seeds.
The first job is to find the field's canonical account of *exactly this failure* and
its ranked value-side fixes. Three orthogonal probes: (1) the DR3 "value-based RL
needs explicit regularization" line; (2) Q-overestimation/divergence + critic
gradient clipping; (3) the "LayerNorm-stabilizes-the-value-net" line. All target the
CRITIC, not the actor (which B1/B2 already saturated).

## Search terms used
1. "DR3 implicit regularization offline RL value function LayerNorm stabilizes deep Q-network divergence"
2. "offline reinforcement learning Q-value overestimation divergence gradient clipping critic stabilization"
3. "LayerNorm value network offline RL prevents catastrophic overestimation extrapolation BNS"

## Findings

### Term 1: "DR3 ... LayerNorm stabilizes deep Q-network divergence"
- [Kumar/Agarwal/Levine et al. 2022] "DR3: Value-Based Deep RL Requires Explicit
  Regularization" (ICLR 2022) — implicit SGD regularization, benign in supervised
  learning, becomes HARMFUL in TD learning: it drives feature **co-adaptation /
  aliasing** (consecutive state-action features become indistinguishable, dot-product
  term grows), degrading the value net. DR3 adds an **explicit regularizer to the
  CRITIC** that penalizes this dot-product term; improves stability + performance on
  Atari, D4RL, robotic manipulation; positioned as a cheap add-on to existing offline
  RL (IQL/CQL-compatible). URL: https://arxiv.org/abs/2112.04716
- [Yang et al. 2023] "Understanding, Predicting and Better Resolving Q-Value
  Divergence in Offline-RL" (SEEM, NeurIPS 2023) — surfaced here and decisive (see
  Term 3). URL: https://arxiv.org/abs/2310.04411

### Term 2: "Q-value overestimation divergence gradient clipping critic stabilization"
- [Field synthesis] Overestimation in unseen state-action space creates a POSITIVE
  FEEDBACK loop -> divergence of the whole training process; actor-critic estimates
  values recursively so small errors COMPOUND. Matches B2's q_mean->254 runaway.
- [BRAC+ , Zhang et al. 2021] "Improved Behavior Regularized Actor Critic" — explicitly
  states behavior regularization ALONE is insufficient; one must **penalize the large
  gradients of the Q function**, else "infinitely large overestimation." Direct
  support for adding gradient clipping / gradient penalty to the critic.
  URL: https://arxiv.org/pdf/2110.00894
- [Kostrikov et al. 2021] "Offline RL with Fisher Divergence Critic Regularization"
  (Fisher-BRC) — regularizes the critic's gradient (Fisher divergence) to bound Q.
  URL: https://proceedings.mlr.press/v139/kostrikov21a/kostrikov21a.pdf
- TD3 clipped-double-Q + target networks named as the standard overestimation control.

### Term 3: "LayerNorm value network prevents catastrophic overestimation"
- [Yang, Zhang, et al. 2023 — SEEM] The bullseye paper. Identifies **self-excitation**
  as the cause: under NTK analysis the Q-network's update forms a self-reinforcing
  feedback loop whose largest kernel eigenvalue (the Self-Excite Eigenvalue Measure,
  SEEM) turns positive and the value blows up — predicting divergence timing/magnitude
  EARLY. The sign-flips + lockstep q/v inflation B2 saw are the empirical signature of
  exactly this. Their #1 recommended fix is **LayerNorm on the value/critic network**,
  which confines Q within the weight-norm bound even for OOD actions, reduces SEEM, and
  avoids the bias that policy-constraint fixes introduce. Works in the extreme (1
  transition) where prior methods fail. Also: LayerNorm lets SAC drop the EMA target
  and still avoid divergence. URL: https://arxiv.org/abs/2310.04411
  Project page: https://offrl-seem.github.io/

## Interpretation (1-3 sentences)
The B2 failure has a precise, named field analogue — TD self-excitation (SEEM) /
feature co-adaptation (DR3) — and the field's #1 ranked fix is a VALUE-SIDE
architectural change (LayerNorm on the critic, or DR3's critic gradient penalty),
not actor regularization. IMPORTANT NUANCE for the brainstormer: B2 part-2 reports
the IQL critic ALREADY carries "pre-existing LayerNorm + wd 1e-4" yet still diverges,
so either the LayerNorm placement is wrong (SEEM places it on the penultimate feature)
or LayerNorm alone is insufficient at the deepened [256,256,256] width — motivating
pairing it with critic gradient clipping / critic-LR drop and checking placement.
