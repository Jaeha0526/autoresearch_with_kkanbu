# Iteration 1 — Stream `d09`, Batch 5

## kkanbu's request
[verbatim, profile=scientist, learn=False, session c5a6ce4d, turn 1]

"Three terms. The B4 falsification already told us the load-bearing distinction — coverage
volume was held fixed and the synthesis operator alone flipped 78.7 to 55.3 — so the search
has to chase the operator, not more coverage. (1) "counterfactual data augmentation imitation
learning state perturbation off-manifold relabel" — that targets the history-preserving
geometric displacement + clean supervisor relabel, exactly the front where I want to know if
anyone has drifted the state while leaving the temporal channel intact rather than corrupting
the action-history. (2) "DAgger noise injection destabilizing temporal smoothing recurrent
policy behavior cloning" — this is the mechanism front: I proved the recent-yaw dependence WAS
the damping low-pass, so I need prior art on noise-relabel stripping stabilizing temporal
structure, including the errors-in-variables / noisy-label-floor failure I hit. (3)
"behavior-constrained data augmentation preserve learned controller invariant offline
navigation" — the mechanism gate. I won't count a coverage lift unless g_recent and k_e stay
near the no-aug baseline, and I want whatever prior art exists on accepting an augmentation
only if a behavioral invariant survives. I'm deliberately dropping the pure
coverage-vs-stability tradeoff front this turn — it's the least load-bearing, because my whole
design holds volume fixed precisely so the operator is the only thing under test."

(graph confidence 0.616; llm_confidence 0.70; not flagged)

## Search terms used
1. "counterfactual data augmentation imitation learning state perturbation off-manifold relabel"
2. "DAgger noise injection destabilizing temporal smoothing recurrent policy behavior cloning"
3. "behavior-constrained data augmentation preserve learned controller invariant offline navigation"

## Findings

### Term 1: "counterfactual data augmentation imitation learning state perturbation off-manifold relabel"
- [Xu et al. 2024] "Offline Imitation Learning with Model-based Reverse Augmentation" (Self-paced
  Reverse Augmentation, SRA) — builds a REVERSE dynamics model that generates trajectories FROM
  expert-UNOBSERVED states TOWARD expert-OBSERVED states (self-paced), so synthesized off-manifold
  states terminate at the expert manifold where reliable actions exist; RL then optimizes returns
  on those paths. This is the closest prior art to the proposed B5 operator: displace the STATE
  off-manifold in the open band, then demonstrate committing-BACK-to-manifold ("committing-from-
  drift") WITHOUT perturbing the action-history channel. URL: https://arxiv.org/abs/2406.12550
- [Zhang et al. 2023] "Offline Imitation Learning with Variational Counterfactual Reasoning" — an
  IDENTIFIABLE VAE generates counterfactual expert-augmentation samples; targets OOD generalization
  and avoids "memorizing poor trajectories." A CLEAN generative counterfactual (model-based), not
  action-noise injection — relevant to the "clean relabel / true invariance" front, though the
  abstract does not confirm it avoids an errors-in-variables target. URL: https://arxiv.org/pdf/2310.04706
- [also surfaced] "Guided Data Augmentation for Offline RL and IL" (GuDA, 2310.18247) — see Term 3.

### Term 2: "DAgger noise injection destabilizing temporal smoothing recurrent policy behavior cloning"
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — reaffirms the B4
  premise: DAgger's systematic noise on the supervisor signal CAN REDUCE performance vs plain BC,
  and "only a SMALL amount of noise is sufficient to reduce covariate shift." This supports the B4
  post-mortem that σ_vyaw≈base-history-std was TOO LARGE (diluted history→label corr to 0.685, raised
  the BC floor 1.9×). URL: http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf
- NO paper found that specifically studies noise-relabel STRIPPING a recurrent/temporal-smoothing
  (damping) structure. PARTIAL DEAD END on the exact "temporal-damping destruction" mechanism — the
  d09-B4 finding (history-dependence = controller damping low-pass) appears to be novel relative to
  retrievable literature; the closest framing is the generic "small-noise-only" DART caution above.

### Term 3: "behavior-constrained data augmentation preserve learned controller invariant offline navigation"
- [Corrado et al. 2023] "Guided Data Augmentation (GuDA)" — constrains augmentation at GENERATION
  time: user-specified sampling distributions restrict augmentations to "task progress" (e.g. maze
  translations only near optimal paths) using DYNAMICS-INVARIANT transforms (rotations/translations/
  reflections that preserve p(s'|s,a)>0). Notably it does NOT post-hoc gate individual augmentations
  — quality is enforced at synthesis, not verified during/after training. URL: https://arxiv.org/html/2310.18247v3
- [2025] "Trajectory-Level Data Augmentation for Offline RL" (2605.13401) and "Scenario Augmentation
  for robot navigation generalization" (2503.01146) surfaced as adjacent coverage-expansion methods
  (not fetched; lower priority given the volume-fixed design).

## Interpretation (1-3 sentences)
SRA (reverse-dynamics, expert-unobserved→expert-observed) is direct prior art for the B5 thesis:
synthesize off-manifold open-band states whose supervised behavior is "return/commit to the
manifold," leaving the action-history channel untouched — exactly the history-preserving
state-displacement operator. GuDA validates the "constrained augmentation" instinct but enforces
quality at GENERATION time and explicitly lacks a post-hoc invariant gate, which makes the B5
mechanism gate (g_recent/k_e must stay near OFF) a genuine novel addition rather than a re-implement.
The specific "noise-relabel destroys controller temporal damping" mechanism has no clean precedent —
B4's finding looks novel.
