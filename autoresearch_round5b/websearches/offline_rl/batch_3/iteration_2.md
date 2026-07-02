# Iteration 2 — Stream `offline_rl`, Batch 3

## Search rationale
Iter 1 named the mechanism (SEEM self-excitation / DR3 co-adaptation) and the #1
fix (LayerNorm on the critic). But B2 part-2 reports the IQL critic ALREADY carries
"pre-existing LayerNorm + wd 1e-4" and STILL diverges — so generic LayerNorm is
evidently insufficient here. Iter 2 resolves the three remaining open questions to
let the brainstormer pick ONE decisive value-side lever: (1) do WIDE/DEEP value nets
diverge more and what actually stops it; (2) does slowing the target-network/Polyak
update reliably help; (3) is IQL's expectile (high tau) itself an overestimation
driver. Specifically chasing WHY LayerNorm-already-present still diverged.

## Search terms used
1. "deep reinforcement learning wide network value divergence harder to stabilize plasticity overestimation"
2. "target network update rate Polyak soft update slows Q-value divergence offline RL stability"
3. "IQL expectile regression value loss instability high expectile overestimation offline RL"

## Findings

### Term 1: "wide network value divergence ... plasticity overestimation"
- [Hussing et al. 2024] "Dissecting Deep RL with High Update Ratios: Combatting
  Value Overestimation and Divergence" — DECISIVE for the LayerNorm-insufficiency
  nuance. Findings: **L2 weight decay AND dropout only "somewhat" reduce divergence,
  not sufficiently**; dual-critic min inadequate. The WINNER is **Output Feature
  Normalization (OFN)**: project the critic encoder output onto the unit sphere
  f(x)=x/||x|| — a "one-line change" that fully mitigates diverging Q-values (agent
  learns even after heavy priming). Also: **optimizer SECOND-ORDER momentum (Adam) is
  the divergence driver** (SGD-w-momentum eliminated it; RMSProp worse). URL:
  https://arxiv.org/html/2403.05996v3
- [Lyle et al. 2024] "Normalization and effective learning rates in RL" — explains
  WHY the critic's pre-existing LayerNorm fails: LayerNorm makes the layer
  scale-invariant, so **its effective LR depends on parameter norm; LayerNorm alone
  does NOT stop parameter-norm growth -> effective LR collapses**. WD "often harms"
  value RL. Fix = **NaP (Normalize-and-Project)**: LayerNorm PRE-activation before
  EVERY nonlinearity + periodic weight re-projection to constant norm + explicit LR
  schedule. URL: https://arxiv.org/html/2407.01800v1
- [Nauman et al. 2024] "Overestimation, Overfitting, and Plasticity in Actor-Critic"
  — overestimation only predicts performance once plasticity is fixed; LayerNorm+WD
  named as stabilizers in hard regimes. URL: https://arxiv.org/html/2403.00514v1

### Term 2: "target network update rate Polyak ... Q divergence"
- [Field synthesis + Hussing 2024] Small Polyak tau = high-bias/low-variance targets;
  slower target updates reduce oscillation/divergence by breaking the
  update-affects-own-target correlation. BUT a key caveat surfaced: empirically
  **"not a strong relationship between model size, target update rate tau, and TD
  error"** and the divergence<->target-speed link "requires further investigation."
  => slowing Polyak is a PLAUSIBLE but WEAK/uncertain lever vs OFN/LayerNorm-placement.
  URL: https://arxiv.org/html/2403.05996v1
- [Kumar 2025] "Compute-Optimal Scaling for Value-Based Deep RL" — value-net scaling
  interacts with batch/update ratio; larger value nets need more care. URL:
  https://arxiv.org/pdf/2508.14881

### Term 3: "IQL expectile ... high expectile overestimation"
- [Kostrikov et al. 2021] IQL — expectile loss asymmetric in tau; as tau->1, V
  approaches the MAX of Q. **tau>0.5 biases V upward**; higher expectile => more
  upward bias => more overestimation fed into the bootstrap. URL:
  https://www.researchgate.net/publication/355221576
- [Field synthesis] In-sample methods like IQL "remain susceptible to catastrophic
  overestimation": an **overfitted V-function captures the initial Q error and
  propagates it among states through bootstrapping**. Recommendation: use
  expectile thresholds CONSERVATIVELY (lower tau) to reduce over-optimistic values.
  Connects to the B1 tau=0.8 -> B2 tau=0.7 history: lowering tau is conservative but
  B2 already did so and still diverged => expectile alone is not the fix; it is a
  secondary value-side knob, not the primary lever.

## Interpretation (1-3 sentences)
The "critic already has LayerNorm yet diverges" puzzle is resolved: LayerNorm alone
is known to be INSUFFICIENT (Hussing: WD/dropout don't suffice; Lyle: vanilla
LayerNorm doesn't bound parameter-norm growth and its placement matters — pre-activation
before every nonlinearity). The field's validated, cheap, divergence-specific value-side
levers are, in mechanism-fit order: **(a) Output Feature Normalization / unit-sphere
critic-feature norm (one-line, "fully mitigates" divergence); (b) correct LayerNorm
placement per SEEM/NaP + a critic-feature regularizer (DR3); (c) critic gradient
clipping (BRAC+/Fisher-BRC)** — with slower Polyak and lower expectile as weaker,
secondary knobs. B2's sign-flip/TD-loss>1000 signature is INSTABILITY (favoring OFN/
LayerNorm/grad-clip) rather than pure value-optimism (which would favor CQL alpha).
