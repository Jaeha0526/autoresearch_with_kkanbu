# Iteration 1 — Stream `pil_control`, Batch 3

## kkanbu's request

kkanbu closed on **ENOUGH at turn 1** but supplied 3 grounding search terms for the head form.
Verbatim answer (session `84ece66e-3388-48d8-b82b-ce48b8c7c109`, learn=False, confidence 0.622 /
llm_confidence 0.72, flagged=false):

> ENOUGH — because the mechanism story here is already clean enough to act on, and that's exactly the
> kind of thing I refuse to muddy with more search. The B2 null is genuinely informative: injecting
> corrective labels and watching the δ0.16 tail NOT move falsifies the corrective-data hypothesis
> outright, and the superposition verdict is the right decomposition — a collision majority that's the
> frozen-locomotion brake ceiling (not mine to fix in this stream) and a timeout minority that's a
> distinct BC-competence failure. The timeout class is the only thing pil_control can honestly move,
> and the diagnosis is precise: an MSE head mode-averaging a symmetric ±0.75 target to ~0. That's not a
> data gap, it's a representational one, and the single-mutation swap to a multimodal head is the
> cleanest possible attribution — same demos, vy frozen, one thing varied. That's my whole discipline:
> isolate the lever, change one thing, make the surviving effect mean something.
>
> If you still want the three terms to ground the head form, I'd run: (1) 'mixture density network
> behavior cloning mode averaging multimodal action head' — to pin the lightest MDN form; (2)
> 'discretized action bins imitation learning continuous control multimodal' — the categorical
> alternative, often the minimal drop-in on an existing regression MLP; (3) 'behavior cloning multimodal
> demonstrations left or right obstacle avoidance averaging' — for the specific symmetric-target failure.
> But I'd bias hard toward whichever form is the truly minimal single-mutation swap on an MLP-regression
> head — a few-Gaussian MDN or a categorical bin head — not a flow or diffusion rearchitecture, since
> the point is a clean attribution, not a bigger model. And keep the falsifier honest: this only counts
> if the timeout minority moves while the collision majority stays flat — otherwise I've just bought a
> score I can't explain mechanistically, which isn't a result to me.

**Decision**: honored ENOUGH as the loop-closing signal (no turn 2), AND ran the 3 grounding terms
kkanbu offered so the brainstormer gets verified prior art rather than a zero-citation report.

## Search terms used
1. "mixture density network behavior cloning mode averaging multimodal action head"
2. "discretized action bins imitation learning continuous control multimodal policy"
3. "behavior cloning multimodal demonstrations left or right obstacle avoidance averaging"

## Findings

### Term 1: MDN / mode-averaging
- [Bishop 1994, via Emergent Mind + Heidenreich notes] Mixture Density Networks — Standard NNs trained
  with MSE/cross-entropy approximate the CONDITIONAL AVERAGE of the target; for multi-valued (inverse)
  mappings this averages two valid modes into an INVALID output (exactly pil_control's ±0.75→~0). MDN
  outputs a Gaussian-mixture (mixing coeffs + means + scales) to represent multimodal targets. Caveat:
  MDN requires setting #components a priori (may not be known), and is prone to mode-collapse /
  numerical instability at training. URL: https://www.emergentmind.com/topics/mixture-density-network ;
  https://hunterheidenreich.com/notes/machine-learning/generative-models/mixture-density-networks/
- [BAKU, arXiv 2406.07539] Efficient multi-task policy transformer uses a GMM action head as the
  standard multimodal-BC output layer (mixture of Gaussians, params part of the policy net). URL:
  https://arxiv.org/pdf/2406.07539
- [EBGAN-MDN, ResearchGate 396372926] Energy-based adversarial framework specifically to fix MDN
  mode-collapse in multi-modal BC — signals plain MDN can mode-collapse without extra machinery. URL:
  https://www.researchgate.net/publication/396372926

### Term 2: discretized / categorical action bins
- [Discretizing Continuous Action Space, arXiv 2408.00309] Discretizing continuous actions = tokenizing
  the control signal; next-token prediction over a discrete vocabulary represents multi-modal
  conditional action distributions WITHOUT collapsing modes into a single mean. Common form: 256
  independent bins per action dimension, parameterized by a mixture of discretized logistics. URL:
  https://arxiv.org/html/2408.00309v1
- [Categorical Policies, arXiv 2508.13922] (FETCHED) Multimodal continuous control via a CATEGORICAL
  latent that selects a discrete behavior MODE, then a Gaussian conditioned on that mode; tested N×M
  configs (N,M=4/8/16 and N=1,M=64). NOTE it is a hierarchical mode-select head (two MLPs), NOT a pure
  per-dim bin head — so slightly heavier than the minimal drop-in. URL: https://arxiv.org/html/2508.13922v1
- [ICLR 2023 "Imitating Human Behaviour", openreview Pv1GPQzRrC8 / arXiv 2301.10677] (abstract fetched;
  full PDF gated) Explicitly states "standard modelling choices in behaviour cloning are limited in
  their expressiveness and may introduce bias" and benchmarks discretized/K-means + Gaussian heads
  against diffusion for multimodal human demos. Key reference for ranking minimal heads. Curse-of-dim
  is the discretization caveat — but pil_control's action is only vx,vyaw (vy frozen) = 2D, so per-dim
  bins are cheap and feasible here. URL: https://arxiv.org/abs/2301.10677

### Term 3: left-or-right avoidance averaging (the specific failure)
- [Implicit BC / IBC, canonical racecar example] When BC is applied to multimodal demos — a driver who
  sometimes steers LEFT and sometimes RIGHT around an obstacle — the learner INTERPOLATES between modes
  and drives STRAIGHT INTO the obstacle. This is pil_control's exact δ0.16 pathology (bimodal ±0.75 →
  averaged ~0 → dithers). Energy-Based Models / Implicit BC assign low energy to ALL feasible modes,
  avoiding the average. URL: https://www.emergentmind.com/topics/behavioral-cloning-bc
- [IMLE Policy, arXiv 2502.12371] Implicit Maximum Likelihood Estimation BC captures ALL modes without
  collapsing/biasing, keeping trajectory diversity even in underrepresented modes when demos are evenly
  split left/right — but is a generative rearchitecture (heavier than a drop-in head). URL:
  https://arxiv.org/pdf/2502.12371
- [Balanced BC from imbalanced datasets, Springer 10.1007/s10514-025-10237-0] Gaussian BC averages over
  modes yielding risky/invalid actions in multimodal regimes; motivates mode-aware reweighting. URL:
  https://link.springer.com/article/10.1007/s10514-025-10237-0

## Interpretation

The field consensus is unambiguous and directly matches the B2 mechanism: MSE/single-Gaussian BC
provably regresses a symmetric bimodal target to its (invalid) mean — the "steer-left-or-right →
straight-into-obstacle" failure is the canonical textbook case. Two minimal drop-in heads exist that
represent the modes: a few-component MDN (Gaussian mixture) or a per-dimension DISCRETIZED/CATEGORICAL
head. Because pil_control's effective action is only 2D (vx, vyaw; vy frozen), the curse-of-dimensionality
caveat on discretization does NOT bite — a per-dim categorical/bin head is the cheapest single-mutation
swap. MDN is the alternative but carries mode-collapse/instability risk (needs #components chosen).
Diffusion / IBC / IMLE all fix the problem but are rearchitectures, which kkanbu explicitly rejects for
attribution cleanliness.
