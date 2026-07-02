# Iteration 3 — Stream `d07`, Batch 2

## Search rationale

Two gaps remained for the brainstormer: (a) the task explicitly named **DR-BC** —
confirm it is a real, citable algorithm and how it reweights toward tail risk; and
(b) sub-question 3, how reweighting INTERACTS with a high-capacity perception/
attention encoder (compound vs conflict) and whether there are known failure modes
(noise amplification, early-stopping cutting off rare-frame optimization) that bear
on combining reweighting with the d08 attention head under d07's val-loss-based
early stopping.

## Search terms used
1. "distributionally robust imitation learning DRO reweighting tail risk behavioral cloning"
2. "sample reweighting interaction representation learning capacity attention encoder rare examples helps or hurts feature learning"
3. (only 2 terms run this turn)

## Findings

### Term 1: "distributionally robust imitation learning DRO reweighting tail risk..."
- [Bhardwaj, Xie, Boots, Ghavamzadeh et al., CDC 2023] "Distributionally Robust
  Behavioral Cloning for Robust Imitation Learning" — a NAMED algorithm **DR-BC**
  with theoretical guarantees; robustifies BC against parameter/state-distribution
  uncertainty with no online interaction. URL: https://mohammadghavamzadeh.github.io/PUBLICATIONS/cdc23.pdf (IEEE https://ieeexplore.ieee.org/document/10383976/)
- [DrilDICE, KAIST AILab NeurIPS 2024] "Mitigating Covariate Shift in BC via Robust
  Stationary Distribution Correction" — distributionally-robust DICE objective over
  arbitrary offline state distributions; directly targets the covariate-shift that
  drives d07's OOD-tail straight-in collisions. URL: https://ailab.kaist.ac.kr/papers/pdfs/2024DrilDICE.pdf
- [general DRO framing] DRO generalizes ERM by OPTIMIZING per-sample weights to
  automatically up-weight high-loss samples — i.e. reshapes the empirical measure so
  hard/informative (near-obstacle) samples dominate gradients. URL (synthesis): from above.
- [Distributional Robustness Loss for Long-tail Learning] — DRO loss for long-tailed
  distributions, the regime d07's near-obstacle frames sit in. URL: https://arxiv.org/pdf/2104.03066

### Term 2: "sample reweighting interaction representation learning capacity attention encoder..."
- [Ren et al. ICML 2018] "Learning to Reweight Examples for Robust Deep Learning" —
  meta-learns per-example weights to MINIMIZE loss on a clean validation set
  consistent with the evaluation procedure; safer than monotone focal weighting when
  rare examples are diverse/noisy. URL: https://arxiv.org/pdf/1803.09050
- [reweighting-dynamics synthesis] KEY INTERACTION CAVEAT: rare examples are
  "seldom optimized at the early stage" because majority-class loss dominates the
  averaged gradient; later, the rare example's larger loss is still diluted by
  averaging, and **early stopping may trigger before rare examples are truly
  optimized.** Bears directly on d07: B1 early-stopped on CLEAN single-view BC val
  loss — the rare near-obstacle frames the tail depends on may be under-fit. URL: https://arxiv.org/pdf/1911.01460 (and Ren 2018 above)
- [two reweighting families] monotone-INCREASING weight w/ loss (focal, hard-example
  mining) suits class imbalance (minority -> higher loss -> upweighted); monotone-
  DECREASING (self-paced) emphasizes clean low-loss samples for noise robustness.
  d07 wants the former (upweight high-loss near-obstacle frames). URL: https://arxiv.org/pdf/1803.09050

## Interpretation (1-3 sentences)

DR-BC / DrilDICE give d07 a principled, named, §5-legal fixed-dataset lever (optimize
per-sample weights to up-weight the high-loss near-obstacle tail rather than the
saturated open-field majority), and the reweighting-dynamics literature explains WHY
B1's plain averaged MSE + clean-val early-stopping under-served the tail: minority
near-obstacle frames are diluted by averaging and may be cut off before they are fit.
The encoder interaction is plausibly COMPLEMENTARY — the d08 attention head supplies
the angular-resolution capacity to READ near-obstacle geometry while reweighting/DR-BC
supplies the gradient incentive to FIT the expert's yaw response there — but Ren-2018's
validation-consistent weighting is the safer instantiation, since naive monotone focal
weighting on a high-capacity attention encoder risks amplifying rare-frame label noise.

## Stop decision: ENOUGH
ENOUGH — all four open questions from summary_so_far are resolved with citable
sources (existence + efficacy of near-obstacle reweighting; the provable recover-vs-
create support bound; the encoder x reweighting interaction; the honest anchor-ceiling
framing). The brainstormer has what it needs to design the slot.
