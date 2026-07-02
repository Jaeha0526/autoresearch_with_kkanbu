# Iteration 1 — Stream `d11`, Batch 1

## kkanbu's request (verbatim)
Target: pure_rl (PPO). Here's my reasoning — d10 should take privileged_rl since
it's the strongest anchor, so d11 should target a genuinely different paradigm to
broaden coverage, and pure_rl is the most interesting tuning subject precisely
because of its anomaly: its delta=0.16 (73%) is HIGHER than its delta=0.12 (69%),
the only paradigm that doesn't decay monotonically out of distribution. That
non-collapse is an orphan result I refuse to file away neatly — it suggests PPO's
on-policy exploration is already inducing something closer to a density-invariant
circuit, and the question is which knob (entropy/exploration noise, LR schedule,
weight decay) amplifies that without overfitting to 0.04. Offline_rl collapses
hardest and is the least tunable for this — I'd leave it. The whole point of
training at a single density 0.04 and weighting OOD heavily is to isolate genuine
learned generalization from incidental coverage, so I want the paradigm where the
survival signal looks least like overfitting and most like a real invariant.
Search terms: (1) "PPO entropy coefficient regularization out-of-distribution
generalization reinforcement learning"; (2) "weight decay vs dropout generalization
gap deep reinforcement learning policy"; (3) "learning rate schedule warmup flat
minima generalization robustness RL".
(graph confidence 0.852; llm_confidence 0.74; flagged=false)

## Search terms used
1. "PPO entropy coefficient regularization out-of-distribution generalization reinforcement learning"
2. "weight decay vs dropout generalization gap deep reinforcement learning policy"
3. "learning rate schedule warmup flat minima generalization robustness reinforcement learning"

## Findings

### Term 1: "PPO entropy coefficient regularization OOD generalization"
- [Xu et al. 2025] "EPO: Entropy-regularized Policy Optimization for LLM Agents RL" —
  PPO+EPO holds OOD success rate >0.6 while baseline PPO frequently drops <0.4; main
  effect is variance reduction + elimination of training oscillation, which most
  benefits OOD where baselines degrade. URL: https://arxiv.org/html/2509.22576v2
- [Milvus ref] entropy regularization encourages a balanced action distribution;
  typical coeff ~0.001; may be fixed, decayed on a schedule, or learned/adaptive.
  URL: https://milvus.io/ai-quick-reference/how-does-entropy-regularization-improve-exploration

### Term 2: "weight decay vs dropout generalization gap deep RL"
- [Cobbe et al. 2019] "Quantifying Generalization in RL" (CoinRun) — both L2 and
  dropout reduce the generalization gap; BEST dropout p=0.1, BEST L2 w=1e-4; L2
  more effective than dropout; regularizers + data-aug synergize.
  URL: https://arxiv.org/pdf/1812.02341
- [Igl et al. 2019] "Generalization in RL with Selective Noise Injection and
  Information Bottleneck" (NeurIPS) — stochastic regularizers like dropout can
  ADVERSELY affect policy-gradient/PPO (injected stochasticity can prematurely end
  episodes); SNI applies noise selectively to fix this.
  URL: https://arxiv.org/pdf/1910.12911

### Term 3: "LR schedule warmup flat minima generalization robustness RL"
- [arXiv 2406.09405] "Why Warmup the Learning Rate?" — warmup mechanism; large LR
  after warmup finds flatter (perturbation-robust -> better-generalizing) minima;
  warmup improves robustness to LR choice. URL: https://arxiv.org/abs/2406.09405
- [arXiv 2510.03164] "Why Do We Need Warm-up? A Theoretical Perspective" + WSD
  (Warmup-Stable-Decay) schedule; cosine's slow early decay favors flat minima
  longer. URL: https://arxiv.org/html/2510.03164v1

## WebFetch note
4 WebFetch deepening calls attempted (EPO, Cobbe, SNI, warmup) — ALL returned no
content: the harness redirects WebFetch to a context-mode plugin (per the
orchestrator's standing directive, WebFetch is unavailable this run; use WebSearch
summaries only). Findings above are from WebSearch result summaries with verified
source URLs. No fabrication; no deep-fetch quotes claimed.

## Interpretation
For PPO OOD survival under fixed single-density (0.04) training, three
architecture-neutral, hyperparameter-only levers emerge: entropy-coefficient
handling (fixed ~1e-3 -> scheduled/adaptive), L2 weight decay ~1e-4 (preferred over
dropout, which risks premature PPO episode termination), and LR warmup + a
flatter-minima-favoring schedule. All legal under "tuning by negation."
