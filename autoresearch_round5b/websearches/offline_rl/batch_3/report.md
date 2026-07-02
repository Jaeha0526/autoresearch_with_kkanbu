# Websearch Report — Stream `offline_rl`, Batch 3

**Stream**: offline_rl
**Batch**: 3
**Total iterations**: 2
**Total WebSearch calls**: 6
**Total WebFetch calls**: 4
**Cap hit**: no (stopped at ENOUGH after iter 2 — mechanism named, value-side fixes
ranked, and the "critic already has LayerNorm yet still diverges" puzzle resolved)

## Search trace

### Turn 1 (iteration_1.md)
**Terms chosen** (and why): B2's decisive diagnostic is a CRITIC/VALUE bootstrap
divergence (q/v blow up in lockstep, sign-flips, TD-loss>1000, universal across
seeds). Find the field's canonical account of THIS failure and its ranked value-side
fixes, via three orthogonal probes.
- "DR3 implicit regularization offline RL value function LayerNorm stabilizes deep Q-network divergence"
- "offline reinforcement learning Q-value overestimation divergence gradient clipping critic stabilization"
- "LayerNorm value network offline RL prevents catastrophic overestimation extrapolation BNS"

**Search resolution**:
- Term 1 -> [iteration_1.md](iteration_1.md)
  - Key finding: DR3 adds an explicit regularizer to the CRITIC that penalizes the
    feature co-adaptation/aliasing dot-product term; IQL/CQL-compatible add-on.
    [cite: https://arxiv.org/abs/2112.04716]
- Term 2 -> [iteration_1.md](iteration_1.md)
  - Key finding: behavior regularization alone is insufficient; one must penalize
    large Q-gradients (gradient clipping / gradient penalty on the critic) or Q
    overestimation diverges via a positive feedback loop. [cite:
    https://arxiv.org/pdf/2110.00894 ; https://proceedings.mlr.press/v139/kostrikov21a/kostrikov21a.pdf]
- Term 3 -> [iteration_1.md](iteration_1.md)
  - Key finding (BULLSEYE): SEEM identifies "self-excitation" (largest NTK eigenvalue
    turns positive) as the divergence cause and ranks **LayerNorm on the critic** as
    the #1 fix; predicts divergence early; works with 1 transition. The B2 sign-flips
    + lockstep q/v inflation are exactly this signature. [cite:
    https://arxiv.org/abs/2310.04411 ; https://offrl-seem.github.io/]

### Turn 2 (iteration_2.md)
**Terms chosen** (and why): Resolve the puzzle that B2's critic ALREADY has LayerNorm
+ wd 1e-4 yet still diverges, and settle the secondary levers (wide nets, target
update rate, expectile).
- "deep reinforcement learning wide network value divergence harder to stabilize plasticity overestimation"
- "target network update rate Polyak soft update slows Q-value divergence offline RL stability"
- "IQL expectile regression value loss instability high expectile overestimation offline RL"

**Search resolution**:
- Term 1 -> [iteration_2.md](iteration_2.md)
  - Key finding (DECISIVE): Hussing 2024 — WD+dropout only "somewhat" reduce
    divergence (insufficient); the WINNER is **Output Feature Normalization (OFN)**,
    a one-line unit-sphere normalization of critic-encoder output that "fully
    mitigates" diverging Q; second-order Adam momentum is the divergence driver.
    Lyle 2024 — vanilla LayerNorm does NOT bound parameter-norm growth (effective LR
    collapses) and must be placed pre-activation before every nonlinearity; WD
    "often harms" value RL. Together these explain why B2's pre-existing critic
    LayerNorm failed. [cite: https://arxiv.org/html/2403.05996v3 ;
    https://arxiv.org/html/2407.01800v1]
- Term 2 -> [iteration_2.md](iteration_2.md)
  - Key finding: slower Polyak/target updates plausibly reduce oscillation, BUT the
    empirical link between model size, tau, and TD error is "not strong" and "requires
    further investigation" => a WEAK/uncertain lever vs OFN/LayerNorm-placement.
    [cite: https://arxiv.org/html/2403.05996v1]
- Term 3 -> [iteration_2.md](iteration_2.md)
  - Key finding: IQL expectile tau>0.5 biases V upward (tau->1 approaches max-Q), so
    higher expectile feeds more overestimation into the bootstrap; an overfitted V
    propagates the initial Q error. Lower (conservative) tau helps, but B2 already
    lowered 0.8->0.7 and still diverged => expectile is a secondary knob, not the
    primary lever. [cite: https://www.researchgate.net/publication/355221576]

## Citations summary
- [Kumar/Agarwal/Levine et al. 2022] "DR3: Value-Based Deep RL Requires Explicit
  Regularization" (ICLR 2022) — https://arxiv.org/abs/2112.04716 — used in: iter 1
- [Yang et al. 2023] "Understanding, Predicting and Better Resolving Q-Value
  Divergence in Offline-RL" (SEEM, NeurIPS 2023) — https://arxiv.org/abs/2310.04411
  / https://offrl-seem.github.io/ — used in: iter 1
- [Zhang et al. 2021] "BRAC+: Improved Behavior Regularized Actor Critic" —
  https://arxiv.org/pdf/2110.00894 — used in: iter 1
- [Kostrikov et al. 2021] "Offline RL with Fisher Divergence Critic Regularization
  (Fisher-BRC)" — https://proceedings.mlr.press/v139/kostrikov21a/kostrikov21a.pdf —
  used in: iter 1
- [Hussing et al. 2024] "Dissecting Deep RL with High Update Ratios: Combatting
  Value Overestimation and Divergence" — https://arxiv.org/html/2403.05996v3
  (v1: https://arxiv.org/html/2403.05996v1) — used in: iter 2
- [Lyle et al. 2024] "Normalization and effective learning rates in RL" —
  https://arxiv.org/html/2407.01800v1 — used in: iter 2
- [Nauman et al. 2024] "Overestimation, Overfitting, and Plasticity in Actor-Critic"
  — https://arxiv.org/html/2403.00514v1 — used in: iter 2
- [Kumar 2025] "Compute-Optimal Scaling for Value-Based Deep RL" —
  https://arxiv.org/pdf/2508.14881 — used in: iter 2
- [Kostrikov et al. 2021] "Offline RL with Implicit Q-Learning (IQL)" —
  https://www.researchgate.net/publication/355221576 — used in: iter 2

## Dead ends
- Target-network / Polyak slowdown (iter 2 term 2): real but field-uncertain — no
  strong measured link between tau and divergence; demoted to a secondary lever, not
  recommended as the single primary lever.
- Pure conservatism / CQL alpha as the primary fix: B2's signature is INSTABILITY
  (sign-flips, TD-loss>1000), not stable-but-optimistic Q, so conservatism-only
  (cql_alpha) is a worse mechanism-fit than the value-net-stability levers — noted,
  not chased further.

## For the brainstormer
- **The B2 failure is a NAMED field phenomenon with a ranked fix list.** It is TD
  "self-excitation" (SEEM, NeurIPS'23) / feature co-adaptation (DR3, ICLR'22): the
  critic's own bootstrap forms a positive-feedback loop and Q/V run away (B2's
  lockstep q_mean->254, sign-flips, val_q_loss 1074 are the textbook signature). The
  fault and the fix are both VALUE-SIDE, confirming the B2 part-7 redirect.
- **Primary lever, highest mechanism-fit and cheapest: a critic-feature NORMALIZATION
  that actually bounds the value, not just any LayerNorm.** Hussing 2024's Output
  Feature Normalization (unit-sphere projection of the critic encoder output,
  f(x)=x/||x||) is a one-line change that "fully mitigates" diverging Q; SEEM's
  LayerNorm-on-critic is the same family. Recommend this as the single B3 lever.
- **CRITICAL nuance — generic LayerNorm is NOT enough, and B2 already had it.** B2's
  critic carries "pre-existing LayerNorm + wd 1e-4" yet still diverged. Field reason
  (Lyle 2024): vanilla LayerNorm does not stop parameter-norm growth and its
  PLACEMENT matters (pre-activation before every nonlinearity); WD "often harms"
  value RL. So the lever must be a *value-bounding* normalization (OFN/unit-sphere or
  SEEM-placed LayerNorm) or a critic-feature regularizer (DR3) — NOT merely "add
  LayerNorm," which is already present. Verify the current critic's LayerNorm
  placement before choosing.
- **Backup/co-lever if a normalization re-wire is too invasive: critic gradient
  clipping.** The policy optimizer already has clip_by_global_norm(1.0); the critic
  has none. BRAC+/Fisher-BRC show bounding the Q-gradient is necessary to stop
  "infinitely large overestimation." This is the cheapest pure-config change and a
  clean single lever, though weaker than feature normalization per the field.
- **Demote these to secondary knobs (do NOT make them the primary lever):** slowing
  the target-network Polyak rate (field link to divergence is "not strong"); lowering
  the IQL expectile further (B2 already went 0.8->0.7 and still diverged); CQL alpha
  conservatism (mechanism-fit is overestimation-optimism, but B2's signature is
  instability). Keep ONE value-side lever so the convergence gate stays interpretable.
- **§5 reading to confirm:** the (512,256,128) immutable is the POLICY core; the
  VALUE/critic is a separate component and the B0 anchor itself ran a narrower
  [256,256]+attention critic. So adding OFN/correct-LayerNorm/grad-clip to — or
  narrowing — the critic does NOT touch the policy core. (Optimizer note: Hussing
  fingers Adam's second-order momentum as the divergence driver — relevant if the
  brainstormer also considers a critic-optimizer tweak, but that risks being a second
  lever.) Keep the (512,256,128) actor + k=1, re-gate with
  `tools/iql_critic_bootstrap_divergence_probe.py` BEFORE reading any composite, then
  re-test k=1.
