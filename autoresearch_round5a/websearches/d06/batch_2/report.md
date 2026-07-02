# Websearch Report — Stream `d06`, Batch 2

**Stream**: d06 (hybrid — cross-paradigm combination / improvement)
**Batch**: 2
**Total iterations**: 2 (turn 1 = 3 searches; turn 2 = ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (2 succeeded; 1 HTTP 403)
**Cap hit**: no (kkanbu returned ENOUGH at turn 2, well under the 5-iteration cap)

> **WebFetch IS available this batch** (unlike d06 batch 1, where ctx_* tools were unregistered).
> Two of three deep-fetches succeeded; the dl.acm soft-attention paper returned HTTP 403
> (paywalled) and rests on its WebSearch snippet only — noted at every use. No fabricated content.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (bearing-preservation first, training-scheme as his pushed prior):
- "direction-aware attention pooling LIDAR obstacle encoding permutation-invariant bearing"
- "soft-argmin spatial attention nearest-obstacle bearing recovery collision avoidance"
- "reward shaping closing-speed penalty density-invariant navigation training scheme vs architecture"

kkanbu attached a load-bearing caveat: d06-B1's eval vx (1.75–1.88) exceeds the demo ceiling
(~1.25), so part of the δ0.16 collision tail may be raw-saturation/vyaw-coupling sitting ON TOP
of the bearing-loss — the B2 slot must DISAMBIGUATE those two, not just chase +3 on the tail.

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: attention (beam-weighting) is the established bearing-preserving alternative to a symmetric pool and retains WHICH-direction info, but direction is resolved IMPLICITLY; no explicit soft-argmin angular readout in the LIDAR-nav literature. [cite: https://arxiv.org/pdf/2208.02879 ; https://arxiv.org/pdf/2310.19670 ; https://www.emergentmind.com/topics/permutation-invariant-self-attention]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: soft-attention DRL collision avoidance weights WHERE the obstacle is, but NO paper shows a soft-argmin head closing an extreme-clutter / OOD-density TAIL — soft-argmin-for-bearing is novel-ish, a design candidate not proven prior art. [cite: https://dl.acm.org/doi/10.1145/3460569.3460573 (paywalled snippet)]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding (STRONG HIT): "Don't Freeze, Don't Crash" (2603.06729, 2026) is a pure TRAINING-SCHEME closing-speed-penalty + potential-shaping intervention (no architecture change) that extends the density operating range past the training distribution and directly fixes the collision-penalty-vs-freezing tradeoff — mechanistically the same reactive-commitment signature as d06-B1's over-ceiling-velocity collision tail. [cite: https://arxiv.org/pdf/2603.06729 ; https://www.sciencedirect.com/science/article/pii/S0019057824005032]

### Turn 2 — ENOUGH
**kkanbu's verdict** (verbatim in [iteration_2.md](iteration_2.md)):
- Enough context: the field evidence "sorted itself cleanly." The closing-speed result (2603.06729)
  converges with d06-B1's own over-ceiling-velocity collision tail, pointing at velocity-saturation /
  reactive-commitment as the live mechanism — and it sits on kkanbu's standing prior that the cheapest
  route to the invariant circuit runs through the TRAINING SCHEME, not architecture.
- The bearing-preserving attention head only ever surfaced as a design candidate with no prior art
  closing an extreme-OOD tail; more searching there buys idea-space coverage, not signal.
- **Slot shape (kkanbu's prescription)**: make B2 the DISAMBIGUATING CONTROL, not a both-at-once bet.
  A **single-coefficient closing-speed / inverse-TTC reward penalty** on the restore recipe, everything
  else held fixed, swept as one scalar (piloted — no literature constant). If the penalty ALONE closes
  the δ0.16 collision tail without giving back the low-density bands → the tail was reactive-commitment,
  NOT bearing-loss, and the architecture branch is unnecessary. Park the bearing-preserving head as the
  fallback the scheme-only result "fails into." Run the cheap, decisive control first.

## Citations summary
- [PointConvFormer 2022] "PointConvFormer: Revenge of the Point-based Convolution" — https://arxiv.org/pdf/2208.02879 — used in: iteration_1 Term 1
- "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation in Dynamic Environments" (2310.19670) — https://arxiv.org/pdf/2310.19670 — used in: iteration_1 Term 1 + deep-fetch
- "Permutation-Invariant Self-Attention" (concept page) — https://www.emergentmind.com/topics/permutation-invariant-self-attention — used in: iteration_1 Term 1
- [Survey] "Deep Learning-Based 3D Object Detection ... Across Different Sensor Modalities" — https://pmc.ncbi.nlm.nih.gov/articles/PMC12431044/ — used in: iteration_1 Term 1
- [Chen et al. 2021, ICMAI] "Applying Soft Attention in Deep Reinforcement Learning for Robot Collision Avoidance" — https://dl.acm.org/doi/10.1145/3460569.3460573 — used in: iteration_1 Term 2 (WebFetch HTTP 403; snippet only)
- [2026, Ocean Eng.] "LLM-guided multi-modal attention spatio-temporal soft Actor-Critic ... underwater collision avoidance" — https://www.sciencedirect.com/science/article/abs/pii/S0029801826013132 — used in: iteration_1 Term 2
- [2026] "Don't Freeze, Don't Crash: Extending the Safe Operating Range of Neural Navigation in Dense Crowds" (2603.06729) — https://arxiv.org/pdf/2603.06729 — used in: iteration_1 Term 3 + deep-fetch (STRONG HIT)
- "Heuristic dense reward shaping for learning-based map-free navigation of industrial AMRs" — https://www.sciencedirect.com/science/article/pii/S0019057824005032 — used in: iteration_1 Term 3

## Dead ends
- **Term 2 (soft-argmin for explicit bearing recovery)**: no prior art demonstrates it closing an
  extreme-OOD / clutter tail; not a dead idea but un-grounded — a design candidate, not evidence.
- **dl.acm soft-attention paper**: WebFetch HTTP 403 (paywalled); could not deep-read, snippet only.
- No term returned zero results; the directional-attention idea-space is well-covered but offers
  only implicit-direction prior art, no explicit-bearing-tail recovery.

## For the brainstormer
- **kkanbu's pick PIVOTED to the training scheme over the architecture.** The B2 slot he prescribed is a
  **single-coefficient closing-speed / inverse-TTC reward penalty** on the restore recipe, everything else
  held fixed, swept as ONE scalar (piloted; no literature constant). This is a disambiguating CONTROL, not a
  both-branches bet.
- **The decisive test**: if the closing-speed penalty ALONE closes the δ0.16 collision tail WITHOUT giving
  back the low-density bands (0.01/0.02), the d06-B1 tail was **velocity-saturation / reactive-commitment**,
  NOT bearing-loss — and the bearing-preserving architecture branch becomes unnecessary. Design the
  falsifier around this disambiguation, not around a raw "+3 on the tail."
- **Strongest field grounding**: "Don't Freeze, Don't Crash" (2603.06729, 2026) — a scheme-only closing-speed
  penalty + potential shaping that extends the density operating range past training, fixing the
  collision-vs-freezing tradeoff. Its failure signature matches d06-B1's over-ceiling-velocity (1.75–1.88 vs
  ~1.25 demo ceiling) collision tail. Use it as the citation anchor and recipe template.
- **Park, don't discard, the bearing-preserving head** (attention pooling / soft-argmin / direction-aware /
  Set-Transformer-with-bearing). It is the fallback the scheme-only result "fails into" if the penalty does
  NOT close the tail. Literature gives implicit-direction attention prior art (2310.19670, PointConvFormer)
  but NO explicit-bearing extreme-OOD-tail recovery — so if pursued later it is genuinely novel and must
  guard against re-introducing order-sensitivity through the back door.
- **Caveat to honor in the slot design**: the closing-speed penalty is on the RL/restore recipe (d06 is a
  hybrid; verify the chosen recipe actually exposes a per-step velocity/collision reward channel — the
  pure_rl reward block has `collision`, `velocity_smoothness`, etc.; an inverse-TTC term would be a new
  shaping coefficient, so confirm it is implementable without touching the immutable core or eval pipeline).
