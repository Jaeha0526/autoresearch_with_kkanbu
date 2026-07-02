# Iteration 1 — Stream `d08`, Batch 4 (FINAL)

## Search rationale
B3's residual: is it GLOBALITY or ATTENTION SPECIFICALLY that is load-bearing?
The B3 websearch already covered MLP-Mixer / RaftMLP / circulant token-mixing
(global, content-independent). To inform a CLEAN global-non-attention mixer for
batch-4, I targeted the THREE candidate families the B3 search did NOT cover, each
a canonical "is self-attention necessary?" architecture: (1) FNet (Fourier token
mixing), (2) gMLP / Spatial Gating Unit ("Pay Attention to MLPs"), (3) GFNet
(Global Filter Networks, learnable frequency-domain global filters). All three are
GLOBAL-receptive-field, content-INDEPENDENT mixers — exactly the property the
batch-4 mixer needs (global AND angle-resolved AND non-attention). I deep-fetched
GFNet (cleanest content-independent global filter, preserves per-token output) and
gMLP (the SGU is provably static; AND its aMLP follow-up isolates WHEN content-
dependent weighting is still needed — directly the two-sided prior we want).

## Search terms used
1. "FNet Fourier token mixing replace self-attention how much accuracy recovered ablation"
2. "gMLP Pay Attention to MLPs spatial gating unit attention-free vs self-attention"
3. "Global Filter Networks GFNet learnable global filters frequency domain token mixing vs attention"

## Findings

### Term 1: "FNet Fourier token mixing..."
- [Lee-Thorp 2021] "FNet: Mixing Tokens with Fourier Transforms" (NAACL 2022) —
  replacing the self-attention sublayer with an UNPARAMETERIZED Fourier transform
  recovers **92-97% of BERT accuracy on GLUE** at 70-80% faster training. A
  parameter-FREE global linear token mix recovers most (but not all) of attention.
  URL: https://arxiv.org/abs/2105.03824
- FNet-Hybrid ablation: re-inserting a FEW attention sublayers recovers the
  remaining gap — i.e. the residual 3-8% is attributable to content-based mixing.
  URL: https://aclanthology.org/2022.naacl-main.319/

### Term 2: "gMLP Pay Attention to MLPs..."
- [Liu 2021] "Pay Attention to MLPs" (NeurIPS 2021) — the Spatial Gating Unit's
  spatial projection matrix W is **STATIC / content-INDEPENDENT** ("independent
  from the input representations", contrasting self-attention's dynamically
  generated weights). gMLP matches ViT on vision and matches Transformer BERT
  pretraining perplexity WITHOUT attention. URL: https://arxiv.org/abs/2105.08050
- CRITICAL two-sided datum (deep-fetch): content-based weighting was specifically
  needed for **cross-sentence ALIGNMENT / RELATIONAL tasks**. gMLP base:
  MNLI 83.7 / SQuAD-v2 70.1 F1; Transformer 85.6 / 78.6; adding a TINY 64-d
  single-head attention (aMLP) -> 85.9 / **80.9**. Single-sentence tasks (SST-2)
  needed no attention. => static global mixing suffices for local/independent
  decisions; DYNAMIC content-based weighting matters when the task requires
  input-dependent RELATIONAL selection among tokens.

### Term 3: "Global Filter Networks GFNet..."
- [Rao 2021] "Global Filter Networks for Image Classification" (NeurIPS 2021 /
  TPAMI 2023) — global filter layer = 2D FFT -> element-wise multiply with
  **learnable global filters (content-INDEPENDENT, applied uniformly, NOT input-
  adapted)** -> inverse FFT. Covers ALL frequencies => genuinely GLOBAL receptive
  field; output is per-token spatial (resolution-preserving after iFFT). Authors
  claim competitive efficiency, **generalization, and robustness** vs transformers
  & CNNs. URL: https://arxiv.org/abs/2107.00645 ; code
  https://github.com/raoyongming/GFNet
- Adaptive Frequency Filters (AFF, arXiv 2307.14008) frames frequency-domain
  multiplication as an efficient GLOBAL token mixer — confirms the family.

## Interpretation (1-3 sentences)
The field gives a clean, design-ready answer on the "could a global non-attention
mixer exist" axis: YES — FNet / gMLP-SGU / GFNet are all GLOBAL, content-
independent, resolution-preserving mixers that recover the BULK of attention's
performance (FNet 92-97%, gMLP at parity on many tasks). BUT the gMLP->aMLP result
is the sharpest PRIOR for d08's two-sided outcome: content-based dynamic weighting
remained specifically necessary precisely on RELATIONAL / alignment tasks — which
is the closest analog to "dynamically select which of 64 beams carries the nearest
obstacle and steer relative to it," suggesting a non-trivial chance d08's mixer
lands BELOW B2 (i.e. attention is specifically load-bearing), making the test
genuinely decisive either way.
