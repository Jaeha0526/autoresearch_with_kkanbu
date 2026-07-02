# Websearch Report — Stream `pil_control`, Batch 3

**Stream**: pil_control
**Batch**: 3
**Total iterations**: 1 (kkanbu returned ENOUGH on turn 1; ran the 3 grounding terms it offered)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (1 succeeded — Categorical Policies; 2 gated — OpenReview verification page + arXiv abstract-only, content recovered from abstract/search snippets)
**Cap hit**: no (closed on ENOUGH at turn 1 of 5)
**kkanbu**: profile `scientist`, all calls `learn=False`, session `84ece66e-3388-48d8-b82b-ce48b8c7c109`. 0 unreachable events.

## Conversation trace with kkanbu

### Turn 1 — kkanbu ENOUGH (with grounding terms)
kkanbu declined to open a multi-turn loop: the B2 mechanism (superposition = frozen-brake collision
majority + BC-mode-averaging timeout minority) is "already clean enough to act on." It endorsed the B3
thesis verbatim — swap the deterministic/MSE head for a MULTIMODAL head, same demos, vy frozen, one
axis varied — and biased HARD toward the minimal single-mutation form (few-Gaussian MDN OR categorical
bin head), explicitly rejecting flow/diffusion rearchitectures for attribution cleanliness. It insisted
the falsifier stay two-sided: timeout minority must move while the collision majority stays flat.

**kkanbu asked for** (grounding terms, executed):
- mixture density network behavior cloning mode averaging multimodal action head
- discretized action bins imitation learning continuous control multimodal policy
- behavior cloning multimodal demonstrations left or right obstacle avoidance averaging

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: MSE/CE nets approximate the CONDITIONAL AVERAGE → invalid output for multi-valued targets; MDN outputs a Gaussian mixture to fix this but needs #components a priori and can mode-collapse. [cite: https://www.emergentmind.com/topics/mixture-density-network]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: per-dim discretized/categorical action bins represent multimodal distributions WITHOUT collapsing to the mean; curse-of-dim caveat does not bite pil_control's 2D effective action (vx,vyaw; vy frozen). [cite: https://arxiv.org/html/2408.00309v1 ; https://arxiv.org/abs/2301.10677]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: the canonical steer-LEFT-or-RIGHT-around-obstacle BC failure IS interpolation-to-straight-into-the-obstacle — pil_control's exact δ0.16 pathology; EBM/IBC/IMLE fix it but are rearchitectures. [cite: https://www.emergentmind.com/topics/behavioral-cloning-bc ; https://arxiv.org/pdf/2502.12371]

## Citations summary (deduplicated, verified URLs)
- [Bishop 1994 — MDN, via Emergent Mind] "Mixture Density Network" — https://www.emergentmind.com/topics/mixture-density-network — iter 1 term 1
- [Heidenreich notes] "Mixture Density Networks: Modeling Multimodal Distributions" — https://hunterheidenreich.com/notes/machine-learning/generative-models/mixture-density-networks/ — iter 1 term 1
- [BAKU, arXiv 2406.07539] "BAKU: An Efficient Transformer for Multi-Task Policy Learning" (GMM action head) — https://arxiv.org/pdf/2406.07539 — iter 1 term 1
- [EBGAN-MDN, ResearchGate 396372926] "EBGAN-MDN: Energy-Based Adversarial Framework for Multi-Modal Behavior Cloning" (fixes MDN mode-collapse) — https://www.researchgate.net/publication/396372926 — iter 1 term 1
- [arXiv 2408.00309] "Discretizing Continuous Action Space with Unimodal Probability Distributions" — https://arxiv.org/html/2408.00309v1 — iter 1 term 2
- [arXiv 2508.13922] "Categorical Policies: Multimodal Policy Learning and Exploration in Continuous Control" (FETCHED; hierarchical mode-select, two MLPs) — https://arxiv.org/html/2508.13922v1 — iter 1 term 2
- [Pearce et al. ICLR 2023] "Imitating Human Behaviour with Diffusion Models" (benchmarks MSE/Gaussian/discretized vs diffusion BC heads; PDF gated, abstract fetched) — https://arxiv.org/abs/2301.10677 (openreview: https://openreview.net/pdf?id=Pv1GPQzRrC8) — iter 1 term 2
- [Emergent Mind survey] "Behavioral Cloning in Imitation Learning" (racecar steer-left/right → straight-into-obstacle; IBC/EBM) — https://www.emergentmind.com/topics/behavioral-cloning-bc — iter 1 term 3
- [IMLE Policy, arXiv 2502.12371] "IMLE Policy: Fast and Sample Efficient Visuomotor Policy Learning" (captures all modes on even left/right split; rearchitecture) — https://arxiv.org/pdf/2502.12371 — iter 1 term 3
- [Springer 10.1007/s10514-025-10237-0] "Towards balanced behavior cloning from imbalanced datasets" (Gaussian BC averages modes → risky/invalid) — https://link.springer.com/article/10.1007/s10514-025-10237-0 — iter 1 term 3

## Dead ends
- OpenReview PDF (Pv1GPQzRrC8) WebFetch returned a browser-verification page (gated); arXiv 2301.10677
  WebFetch returned abstract-only (no results tables). Head-ranking specifics recovered from the abstract
  + search snippets, flagged as abstract-level not full-text (the brainstormer should treat the
  MDN-vs-discretized-vs-diffusion ranking as directional, not a quoted benchmark).
- Categorical Policies (2508.13922) turned out to be a HIERARCHICAL mode-select head (categorical latent
  → conditioned Gaussian, two MLPs), NOT a pure per-dim bin head — heavier than the minimal drop-in, so
  not the cheapest single-mutation form.

## For the brainstormer
- **The B2 mechanism has exact textbook prior art.** The δ0.16 timeout class — bimodal ±0.75 escape
  turn mode-averaged to an indecisive ~0 vyaw — is the CANONICAL multimodal-BC failure ("steer left OR
  right around an obstacle" → MSE interpolates → drives straight in). This is not a fringe hypothesis;
  it is the standard motivating example for multimodal policy heads. The B3 thesis is well-founded.
- **Two minimal single-mutation head forms qualify; both keep the immutable [512,256,128] core MLP** and
  swap ONLY the output layer + loss (data, vy-freeze, hyperparameters all held at B0):
  1. **Per-dimension DISCRETIZED / CATEGORICAL head** (K bins per action dim, cross-entropy loss,
     argmax or expected-bin at deploy). Represents multimodality without collapsing to the mean. The
     usual curse-of-dimensionality caveat does NOT apply — pil_control's effective action is only 2D
     (vx, vyaw; vy frozen) — so per-dim bins are cheap. Watch: quantization jitter (mitigate with
     enough bins / a small mixture-of-logistics or bin-interpolation at deploy).
  2. **Few-component Gaussian MDN head** (e.g. 2-3 mixture components on vyaw, matching the ±0.75
     bimodality). Represents the two turn directions directly. Watch: needs #components chosen a
     priori and is prone to mode-collapse/numeric instability — may need a stabilizing loss (the
     EBGAN-MDN citation exists precisely because plain MDN collapses).
  3. **REJECT for this batch** (kkanbu, explicit): diffusion policy / IBC-EBM / IMLE / normalizing
     flow. They solve the problem but are rearchitectures that break the clean single-axis attribution.
- **kkanbu's ranking bias**: whichever is the TRULY minimal drop-in on the MLP-regression head. The
  per-dim categorical head is arguably the cleaner single-mutation (pure output-layer + loss swap, no
  component-count hyperparameter, no mode-collapse failure mode) given the 2D action; the few-Gaussian
  MDN is the natural runner-up if a categorical head's quantization proves too jittery for vyaw.
- **Two-sided falsifier (carry verbatim into the card, kkanbu-insisted)**: FALSIFIED unless the δ0.16
  TIMEOUT rate falls by a meaningful margin AND |vyaw| at δ0.16 escape events rises toward the
  demonstrated 0.72 with REDUCED sign-change churn — NOT by trading timeouts into collisions, NOT by
  regressing the low-density bands. If timeouts close but composite barely moves, that is NOT a null —
  it is positive confirmation that the residual δ0.16 tail is the shared frozen-brake locomotion ceiling
  (a clean boundary result for the round thesis). Keep vy frozen so the head swap is the only lever.
- **Cross-stream boundary**: pil_control-B3 attacks the pil_control-DISTINCT timeout/mode-averaging
  class; it is orthogonal to the sibling frozen-loco-COLLISION-ceiling fixes (d06 CBDR, d11 inference
  cap, privileged_rl PBRS, pure_rl decel system-ID). Do not let a B3 proposal drift into the shared
  collision ceiling — the head swap should leave the collision majority essentially unchanged.
