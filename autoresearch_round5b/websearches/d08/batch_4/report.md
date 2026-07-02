# Websearch Report — Stream `d08` (totally-new, anchorless), Batch 4 (FINAL)

**Stream**: d08
**Batch**: 4
**Total iterations**: 2 (ENOUGH declared at end of iteration 2)
**Total WebSearch calls**: 6
**Total WebFetch calls**: 2 (both succeeded: GFNet abstract, gMLP ar5iv)
**Cap hit**: no

Context: d08 is anchorless — bar = card `expected_falsification` clause + the B2
win / B1-B3 floor, NOT a composite anchor. Arc: B1 density-INVARIANT set-pool
FALSIFIED R=0.611; B2 global self-ATTENTION CONFIRMED 3-seed R=0.821 (+21pp); B3
LOCAL circular-1D-CNN FALSIFIED R=0.616 (mechanism PROVED global-attention-
necessity, not underfit: B3's per-beam channel RF is 100%-local +/-6 beams,
incapable of "global AND angle-resolved"). Batch-4 residual: is it GLOBALITY (any
form) or SELF-ATTENTION SPECIFICALLY (content-based dynamic weighting) that is
load-bearing? Test = a GLOBAL-receptive-field, NON-attention, angular-resolution-
PRESERVING beam mixer. Two-sided: R~0.82 => globality is the mechanism (attention
not special); R~0.61 => content-based weighting is specifically load-bearing.

## Search trace

### Turn 1 — the three uncovered global-content-independent mixer families
**Terms chosen** (and why): the B3 search already covered MLP-Mixer / RaftMLP /
circulant token-mixing; target the three canonical "is attention necessary?"
architectures it did NOT cover, all GLOBAL + content-INDEPENDENT.
- "FNet Fourier token mixing replace self-attention ... ablation"
- "gMLP Pay Attention to MLPs spatial gating unit attention-free vs self-attention"
- "Global Filter Networks GFNet learnable global filters frequency domain ..."

**Search resolution** → [see iteration_1.md](iteration_1.md)
- FNet: an UNPARAMETERIZED global Fourier token mix recovers **92-97% of BERT GLUE
  accuracy**; hybrid ablation shows the residual gap is recovered by re-inserting a
  few attention layers (content-based mixing buys the last few %). [cite: arXiv 2105.03824]
- gMLP: Spatial Gating Unit's spatial projection is provably **STATIC / content-
  INDEPENDENT**; matches ViT/BERT WITHOUT attention. KEY two-sided datum: content-
  based weighting was specifically needed on **relational/alignment tasks** (MNLI,
  SQuAD-v2 70.1->80.9 F1 with tiny attention = aMLP). [cite: arXiv 2105.08050]
- GFNet: learnable frequency-domain **global filter is content-INDEPENDENT**,
  covers all frequencies (global RF), per-token output after iFFT; claims
  competitive generalization & robustness vs transformers. [cite: arXiv 2107.00645]

### Turn 2 — remaining two candidate designs + the OOD-generalization axis
**Terms chosen** (and why): close FiLM/SE global-broadcast and dilated full-ring
CNN designs; seek direct evidence on whether static global mixing generalizes OOD
as well as content-based attention (the d08 decision variable).
- "FiLM ... squeeze-and-excitation re-inject global summary per element"
- "dilated 1D convolution stacked exponential receptive field WaveNet ..."
- "does self-attention generalize OOD better than MLP-Mixer static token mixing ..."

**Search resolution** → [see iteration_2.md](iteration_2.md)
- FiLM/SE: global-pool -> per-feature affine -> modulate tokens. CAVEAT: vanilla
  SE/FiLM gate is per-channel and angle-AGNOSTIC; only "global AND angle-resolved"
  if it MODULATES (not replaces) the retained per-beam profile — else the global
  pathway re-introduces B1's angle-blindness. [cite: arXiv 1709.07871]
- Dilated WaveNet: dilation doubling {1,2,4,8,16,32} reaches full-ring (>=64) RF in
  6 layers, resolution-preserving; with CIRCULAR padding this is the MINIMAL
  single-variable upgrade of B3 (same conv operator, RF local->global). [cite: arXiv 1609.03499]
- OOD axis: static token-mixing has stronger fitting but greater OVERFITTING risk
  and weaker generalization inductive bias; input-dependent attention "could
  better adapt to distribution shifts." No direct empirical OOD benchmark, but the
  lean matches gMLP->aMLP: static mixing may recover in-dist but NOT OOD-retention.
  [cite: arXiv 2106.14882 ; arXiv 2111.04060]

## Citations summary
- [Lee-Thorp 2021] "FNet: Mixing Tokens with Fourier Transforms" — https://arxiv.org/abs/2105.03824 — iter 1
- [FNet NAACL 2022 anthology] — https://aclanthology.org/2022.naacl-main.319/ — iter 1
- [Liu 2021] "Pay Attention to MLPs" (gMLP / aMLP) — https://arxiv.org/abs/2105.08050 ; ar5iv https://ar5iv.labs.arxiv.org/html/2105.08050 — iter 1
- [Rao 2021] "Global Filter Networks for Image Classification" (GFNet) — https://arxiv.org/abs/2107.00645 ; code https://github.com/raoyongming/GFNet — iter 1
- [AFF 2023] "Adaptive Frequency Filters As Efficient Global Token Mixers" — https://arxiv.org/pdf/2307.14008 — iter 1
- [Perez 2018] "FiLM: Visual Reasoning with a General Conditioning Layer" — https://arxiv.org/pdf/1709.07871 — iter 2
- [van den Oord 2016] "WaveNet: A Generative Model for Raw Audio" — https://arxiv.org/pdf/1609.03499 — iter 2
- [dilated-conv RF primer] — https://www.abhik.ai/concepts/deep-learning/dilated-convolutions — iter 2
- ["Rethinking Token-Mixing MLP" 2021] — https://arxiv.org/pdf/2106.14882 — iter 2 (also cited in B3 search)
- ["Survey on Visual Deep MLP" 2021] — https://arxiv.org/pdf/2111.04060 — iter 2
- ["When Shift Operation Meets Vision Transformer" 2022] — https://arxiv.org/pdf/2201.10801 — iter 2

## Dead ends
- No direct empirical paper benchmarking attention vs static token-mixing on an
  OOD / distribution-shift protocol was found; the OOD claim is the field's
  theoretical/inductive-bias lean (2106.14882, 2111.04060), attributed as such, not
  a verbatim benchmark. Flagged so the brainstormer treats the OOD prior as a lean,
  not a measured result.
- GFNet abstract did not give head-to-head DeiT/Mixer numbers or an explicit OOD
  result (only "competitive generalization/robustness"); the per-token-resolution
  property is inferred from the FFT->multiply->iFFT structure, not quoted verbatim.

## For the brainstormer
- **The batch-4 mixer is well-supported and design-ready; FIVE literature-grounded
  global-non-attention candidates now exist** (all GLOBAL RF, angular-resolution-
  preserving, NON-attention): (1) **token-mixing MLP over the 64 beams** (MLP-Mixer
  /circulant; cleanest content-independent CONTRAST vs B2), (2) **dilated full-ring
  circular CNN** (WaveNet dilations 1,2,4,8,16,32 + circular pad; the MINIMAL
  single-variable change from B3 — same conv operator, only RF local->global, which
  most cleanly isolates "globality"), (3) **GFNet frequency-domain global filter**
  (content-independent, all-frequency), (4) **FNet unparameterized Fourier mix**,
  (5) **FiLM/SE global-broadcast** — usable ONLY if it modulates rather than
  replaces the per-beam profile.
- **Recommended primary design: the DILATED FULL-RING CIRCULAR CNN.** It is the
  tightest single-variable swap (B3 holds everything fixed except RF: local->global
  via dilation; circular padding already validated as shift-equivariant in B3), so
  it isolates GLOBALITY from the conv-vs-attention operator axis with minimal
  confound. VERIFY globality with tools/lidar_head_receptive_field_probe.py (RF
  spread >> +/-6, non-diagonal heatmap) BEFORE trusting its R, per B3 part-7.
- **Pre-register the two-sided readout AND an intermediate outcome.** R~0.82 =>
  mere globality is the mechanism (attention sufficient, not necessary); R~0.61 =>
  content-based query-key weighting specifically load-bearing. The field gives a
  genuine prior toward the SECOND: gMLP needed tiny attention precisely on
  RELATIONAL/alignment tasks (SQuAD 70.1->80.9), and the token-mixing-MLP literature
  leans that static mixing overfits / generalizes worse under distribution shift.
  Threading gaps = dynamically selecting which beam carries the nearest obstacle =
  a relational/alignment-like operation -> a non-trivial chance the static global
  mixer recovers IN-DIST success but NOT OOD-density retention. Pre-register an
  intermediate R (between 0.61 and 0.82) as "partial recovery: globality necessary
  but content-based weighting adds the remainder," mirroring FNet's 92-97% / aMLP gap.
- **Keep the contract byte-matched to B2/B3**: free auxiliary mixer only, immutable
  core MLP (512,256,128) fed an unpooled per-beam representation; LIDAR-only 64-beam
  ring; BC velocity vehicle; demos sliced k=1/69D from the canonical bundle (no
  re-collection); train delta=0.04; eval immutable six-density sweep; capacity
  guardrail (don't out-param B2's ~305k; a SIMPLER global mixer matching attention
  is the cleaner positive result). d08 anchorless => single-seed-final acceptable on
  a clearly-falsified outcome; gate seeds 2+3 on the cratered threshold otherwise.
- **Avoid the FiLM/SE trap**: a naive per-channel global gate is angle-agnostic and
  would re-collapse toward B1. If the brainstormer picks FiLM/SE, the per-beam
  profile MUST be preserved and merely modulated by the global summary.
