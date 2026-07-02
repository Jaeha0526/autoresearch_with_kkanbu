# Websearch Report — Stream `d11`, Batch 1

**Stream**: d11 (tuning-within-constraint)
**Batch**: 1
**Total iterations**: 3
**Total WebSearch calls**: 9
**Total WebFetch calls**: 2 attempted, 0 succeeded (intercepted/redirected to an
  unavailable context-mode tool — noted; all findings come from WebSearch summaries)
**Cap hit**: no (stopped at iteration 3 with ENOUGH; field context sufficient)

## Distinct-angle decision (vs d10)

d10's batch_1 websearch dir exists but was **empty** at read time (parallel run —
target unreadable). Per orchestrator guidance the default split is: d10 grinds an
RL paradigm's optimization schedule; d11 grinds a data-driven paradigm / different
knob family. d11 therefore targets a **Behavior-Cloning paradigm (`pil_control`,
velocity BC; anchor 78.72 weighted, OOD drop -30 pp from δ=0.04->0.16)** via the
**regularization / normalization / data-representation** knob family — NOT the RL
exploration/reward schedule family. Signal generalizes to any BC/offline baseline
the brainstormer ultimately assigns.

## Search trace

### Turn 1 (iteration_1.md)
**Terms chosen** (and why): map the three highest-value tuning-legal levers for a
covariate-shift / OOD gap.
- "behavior cloning covariate shift regularization weight decay generalization"
- "exponential moving average ... EMA improves policy generalization deep RL"
- "observation normalization deep reinforcement learning robustness generalization"

**Search resolution**:
- BC covariate shift → [see iteration_1.md]. Key finding: covariate shift (compounding
  off-distribution error) is exactly d11's δ=0.04->0.16 collapse; Stable-BC/Lipschitz
  fixes use *penalties* = new losses (out of scope), leaving weight decay / latent
  compression as the legal residue. [cite: openreview.net/pdf?id=lHcvjsQFQq]
- EMA weights → Key finding: EMA of weights = free (no loss/arch) implicit regularizer
  that finds wider optima and generalizes better. [cite: arxiv.org/abs/2411.18704]
- Observation normalization → Key finding: RSNorm (running-stats obs norm) drives
  generalization in deep RL; min-max vs RMS/EMA-stats is a tunable choice; §5 allows
  normalization changes. [cite: arxiv.org/pdf/2410.09754, arxiv.org/pdf/2306.00656]

### Turn 2 (iteration_2.md)
**Terms chosen** (and why): pull concrete settings + scope boundaries.
- "SimBa ... RSNorm weight decay layer normalization ... OOD scaling results"
- "weight decay dropout offline RL generalization hyperparameter ablation"
- "batch size learning rate generalization gap large batch sharp minima"

**Search resolution**:
- SimBa → Key finding: RSNorm is tuning-legal; SimBa's residual blocks + post-LN are
  ARCHITECTURE changes (forbidden — core MLP immutable). Extract RSNorm only.
  [cite: arxiv.org/html/2410.09754v1]
- WD/dropout ablation → Key finding: concrete grid dropout∈{0.1,0.2}, weight
  decay∈{1e-4..1e-7} (a study chose p=0.1, wd=1e-6); **dropout does NOT stack with
  weight decay + augmentation** (anti-synergy). [cite: arxiv.org/pdf/1910.12911]
- Batch/LR → Key finding: large batch (pil_control default=1024) → sharp minima →
  worse generalization; reduce batch or LR-scale to recover flat-minima benefit.
  [cite: arxiv.org/abs/1609.04836]

### Turn 3 (iteration_3.md)
**Terms chosen** (and why): ground in the LIDAR-nav modality + nail two concrete
recipes (SWA, training-time noise) and their §5 legality.
- "LIDAR robot navigation ... generalization obstacle density domain randomization"
- "stochastic weight averaging SWA flat minima ... generalization"
- "input noise injection ... imitation learning covariate shift DART"

**Search resolution**:
- LIDAR nav DR → Key finding: density/position randomization across training =
  curriculum (FORBIDDEN, δ fixed); observation-noise randomization is the legal,
  still-useful slice. [cite: sciencedirect.com/.../S0957417424000678]
- SWA → Key finding: average snapshots under last-25% constant-LR → flat minima;
  SWAD frames this explicitly as domain generalization. [cite: arxiv.org/abs/2102.08604,
  pytorch.org/blog/stochastic-weight-averaging-in-pytorch/]
- DART → Key finding: DART proper re-collects noisy demos (risky vs "no new
  paradigm"); the legal residue is training-time obs/LIDAR-noise injection on the
  existing dataset. [cite: proceedings.mlr.press/v78/laskey17a/laskey17a.pdf]

## Citations summary
- [Emergent Mind] "Behavior Cloning (BC) Overview" — https://www.emergentmind.com/topics/behavior-cloning-bc — iter 1
- [Mukherjee/Losey 2024] "Stable-BC: Controlling Covariate Shift With Stable Behavior Cloning" — https://www.researchgate.net/publication/387784113_Stable-BC_Controlling_Covariate_Shift_With_Stable_Behavior_Cloning — iter 1
- [2025] "Mitigating Covariate Shift in Behavioral Cloning via Robust Stationary Distribution Correction" — https://openreview.net/pdf?id=lHcvjsQFQq — iter 1
- [2024] "Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits" — https://arxiv.org/abs/2411.18704 — iter 1
- [Emergent Mind] "Exponential Moving Average Regularization" — https://www.emergentmind.com/topics/exponential-moving-average-regularization — iter 1
- [Lee et al. 2024/ICLR25] "SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL" — https://arxiv.org/abs/2410.09754 (html: https://arxiv.org/html/2410.09754v1 ; iclr: https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/iclr25simba.pdf) — iter 1,2
- [Li et al. AAMAS24] "Normalization Enhances Generalization in Visual RL" — https://arxiv.org/pdf/2306.00656 — iter 1
- [Igl et al. 2019] "Generalization in RL with Selective Noise Injection and Information Bottleneck" — https://arxiv.org/pdf/1910.12911 — iter 2
- [LinkedIn advice synth] "dropout & weight decay tuning" (reports dropout∈{0.1,0.2}, wd∈{1e-4..1e-7}) — https://www.linkedin.com/advice/1/how-can-you-use-dropout-weight-decay-optimize-3k9zc — iter 2
- [2025] "Sparse-Reg: Improving Sample Complexity in Offline RL using Sparsity" — https://arxiv.org/pdf/2506.17155 — iter 2
- [Keskar et al. 2016] "On Large-Batch Training: Generalization Gap and Sharp Minima" — https://arxiv.org/abs/1609.04836 — iter 2
- [Hoffer et al. 2017] "Closing the Generalization Gap in Large Batch Training" — https://arxiv.org/pdf/1705.08741 — iter 2
- [Wang et al. 2024] "Autonomous navigation ... off-policy RL with curriculum learning" — https://www.sciencedirect.com/science/article/pii/S0957417424000678 — iter 3
- [Tai et al. 2018] "DRL Navigation Skills for Wheel-Legged Robots" — https://arxiv.org/pdf/1804.10500 — iter 3
- [Izmailov et al. / PyTorch] "Stochastic Weight Averaging in PyTorch" — https://pytorch.org/blog/stochastic-weight-averaging-in-pytorch/ — iter 3
- [Cha et al. NeurIPS21] "SWAD: Domain Generalization by Seeking Flat Minima" — https://arxiv.org/abs/2102.08604 — iter 3
- [Kaddour et al. 2022] "SWA vs SAM: A Fair Comparison of Two Flat-Minima Optimizers" — https://arxiv.org/abs/2202.00661v3 — iter 3
- [Laskey et al. CoRL17] "DART: Noise Injection for Robust Imitation Learning" — http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf (overview: https://www.emergentmind.com/papers/1703.09327) — iter 3

## Dead ends
- WebFetch (arXiv PDF/abs) → intercepted and redirected to an unavailable
  context-mode tool; could not deepen any single source. Mitigated by extra
  WebSearch queries; all claims rest on WebSearch result summaries.
- Stable-BC / Lipschitz-regularized BC → strong covariate-shift fixes but rely on
  Jacobian/spectral *penalty losses* → NEW LOSS, excluded by §5 tuning negation.
- Domain randomization of obstacle density/positions → training-distribution change
  = curriculum, FORBIDDEN (training δ fixed at 0.04). Only obs-noise survives.
- SimBa residual blocks + post-LN → architecture change around the immutable core
  MLP, excluded; only RSNorm carried forward.

## For the brainstormer
- **Target the OOD generalization gap, not in-distribution fit.** pil_control already
  hits 92% at δ=0.04 but drops ~30 pp by δ=0.16; the composite up-weights OOD (δ>0.04),
  so the win is flatter high-density success. Frame the slot as "close the BC
  covariate-shift gap with regularization, no new loss/arch."
- **Tuning-legal knob menu (all §5-clean):** weight decay (start 1e-4/1e-5, grid to
  1e-7), observation normalization (RSNorm / running-stats vs current scheme — §5
  explicitly permits normalization changes), EMA-of-weights (decay ~0.999-0.9999,
  eval the EMA copy) or SWA (last-~25% constant-LR weight averaging; SWAD shows this
  is a domain-generalization recipe), smaller batch / LR-scaled batch (pil_control
  default 1024 risks sharp-minima overfitting), and training-time Gaussian obs/LIDAR
  noise injection on the EXISTING demos (DART idea, no re-collection). action_history
  k is also legal but is more a smoothness knob (default k=1).
- **Design constraint — interactions:** do NOT stack dropout with weight decay +
  augmentation (documented anti-synergy); separate them onto distinct arms.
- **Scope guardrails to honor:** EXCLUDE Stable-BC/Lipschitz/Jacobian penalties (new
  losses), SimBa residual+LN blocks (architecture), and any training-density/position
  randomization (curriculum). These are the tempting-but-illegal options.
- **Single-arm, single-knob bias:** anchors are single-seed (degenerate CI) and the
  eval determinism floor is ±0.3 pp / sub-2 pp is not real signal (§2) — propose a
  small number of well-separated arms so an effect can clear seed noise, rather than
  a many-knob joint sweep that confounds attribution.
