# Iteration 1 — Stream `d08`, Batch 3

## Search rationale
Batch-3 is a single-variable NECESSITY ABLATION: does a non-attention,
non-pooling, angular-structure-PRESERVING LIDAR encoder recover B2's OOD
retention (R≈0.82), or fall back to B1's pooled R=0.611? The three candidate
encoders (per-beam shared MLP, circular/1D ring CNN, lightweight order-preserving
mixer) map to three literatures: (1) circular convolution on a 1D ring for the
beam-63↔0 wraparound; (2) direct attention-vs-conv ablations in LiDAR navigation
("is self-attention necessary"); (3) the broader vision-backbone result that
attention is NOT necessary if token-mixing is preserved (MLP-Mixer family) — the
field analog of B2's finding that per-beam structure, not the attention weighting,
is load-bearing.

## Search terms used
1. "circular convolution 1D ring lidar scan shift-equivariant navigation policy"
2. "attention vs convolution ablation lidar navigation is self-attention necessary"
3. "MLP-Mixer token mixing attention not necessary ablation"

## Findings

### Term 1: "circular convolution 1D ring lidar scan shift-equivariant"
- [Schubert 2019] "Circular Convolutional Neural Networks for Panoramic Images and Laser Data" (IV 2019) — directly applies circular conv to 360° 1D-ring panoramic/laser data; left boundary connects to right; circular conv yields shift-equivariance (a trained pattern responds identically regardless of where on the ring it sits). URL: https://www.tu-chemnitz.de/etit/proaut/publications/schubert19_IV.pdf  (PDF binary — content from search snippet; abstract corroborated)
- [arXiv 2405.10793] CCTNet — single-column/standard conv ignores the ring topology (zero-padding gives viewpoint-dependent results); circular conv treats the two range-image boundaries as connected → consistent features under column-shift (= xy-plane rotation). URL: https://arxiv.org/pdf/2405.10793
- [arXiv 2210.11029] DeepRING — roto-translation-invariant LiDAR representation via ring structure; corroborates that the ring's circular shift is bounded in [0,2π) and standard linear conv cannot guarantee equivariance at borders. URL: https://arxiv.org/pdf/2210.11029
- Mechanism (synthesized from snippets): standard 1D conv + zero-pad = NOT shift-equivariant on a closed ring; **circular padding** (wrap beam 63→0) is the minimal fix. Maps exactly to §12.8 "circular CNN: shift-equivariant on the ring (beam 63↔0)".

### Term 2: "attention vs convolution ablation lidar navigation is self-attention necessary"
- [arXiv 2310.19670] "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation" — ablation: removing attention components drops success; BUT the gain is attributed to selective attention on *collision-relevant subsectors* — i.e. preserving/selecting per-sector LiDAR structure. URL: https://arxiv.org/html/2310.19670v2
- [arXiv 2510.20092] "Attentive Convolution: Unifying the Expressivity of Self-Attention with Convolutional Efficiency" — argues attention and convolution are COMPLEMENTARY; self-attention can be an *alternative to* convolution and vice-versa, not strictly required. URL: https://arxiv.org/html/2510.20092v1
- [CVPR 2022] "On the Integration of Self-Attention and Convolution" (ACmix) — self-attention and convolution share a heavy 1×1-conv computation; one can be re-expressed largely in terms of the other → weak evidence that a conv encoder can recover most of attention's representational content. URL: https://openaccess.thecvf.com/content/CVPR2022/papers/Pan_On_the_Integration_of_Self-Attention_and_Convolution_CVPR_2022_paper.pdf
- Interpretation hook: the LiDAR-nav ablation says "some structure-aware mixing matters," NOT "self-attention specifically matters" — consistent with B2's seed-interchangeable attention polarity.

### Term 3: "MLP-Mixer token mixing attention not necessary ablation"
- [arXiv 2105.01601] MLP-Mixer — competitive vision backbone with NO convolution and NO self-attention; separates token-mixing from channel-mixing. URL: https://ar5iv.labs.arxiv.org/html/2105.01601
- [arXiv 2106.14882] "Rethinking Token-Mixing MLP" — proposes a **Circulant Channel-Specific (CCS)** token-mixing MLP that is *spatial-invariant* (circulant = ring-structured weight sharing), fewer params, higher ImageNet acc than vanilla token-mixing. Directly unites the "ring-structure" and "no-attention" threads. URL: https://arxiv.org/abs/2106.14882
- [arXiv 2108.04384] RaftMLP — "How Much Can Be Done Without Attention?" attention-free MLP token-mixing competitive with vision transformers. URL: https://arxiv.org/pdf/2108.04384
- Key field claim (from snippets): "while convolution and attention are both SUFFICIENT, NEITHER is NECESSARY"; ViT effectiveness may owe more to **patch (token) embedding** than to self-attention. Field analog of B2's load-bearing per-beam tokenization.

## Interpretation (1-3 sentences)
The literature broadly supports the batch-3 hypothesis that attention is NOT
specifically necessary: in vision, attention and convolution are interchangeable
and a structure-preserving token-mixing MLP (esp. a *circulant/ring-structured*
one) matches attention, with effectiveness attributed to the token embedding
(≈ B2's per-beam tokenization) rather than the mixing operator. For the ring
geometry, circular padding (beam 63↔0) is the minimal, well-established design to
make a 1D CNN shift-equivariant — the cleanest non-attention candidate encoder.
