# Websearch Report — Stream `d08` (totally-new, anchorless), Batch 2

**Stream**: d08
**Batch**: 2
**Total iterations**: 3 (ENOUGH declared)
**Total WebSearch calls**: 7
**Total WebFetch calls**: 6 (2 PDF-binary failures recovered via abstract/HTML)
**Cap hit**: no

Context: H_d08 (density-INVARIANT PointNet set head) was FALSIFIED in batch 1 (composite 66.89
vs pil_control 78.72; high-density retention −16.8 pp). Mechanism: max+mean pooling makes the
policy output invariant to obstacle COUNT and nearly LIDAR-blind in speed → cannot thread gaps
or add caution → collision-dominated, monotone-in-density failure. Positive lesson: aim for
density-EQUIVARIANCE (angular-structure-preserving, clutter-sensitive), not invariance.

## Search trace

### Turn 1 — angular-structure-preserving LIDAR encoders
**Terms (why):** the falsification points to encoders that keep per-beam angular structure and
change with clutter — §12.8's attention, transformer backbones, ring-equivariant circular conv.
- attention LIDAR beam encoder
  - Key finding: attention-based nav generalizes best to unseen environments vs CNN extractors. [https://arxiv.org/html/2310.19670v2]
- transformer policy backbone 2D LiDAR
  - Key finding: LiCS = behavior cloning with a Transformer, robust in highly cluttered space — a direct vehicle match. [https://arxiv.org/abs/2406.14947]
  - Key finding: more powerful LiDAR autoencoders do NOT reliably help nav RL — capacity is non-monotone for generalization (corroborates batch-1 lesson). [https://arxiv.org/abs/2102.02127]
- circular convolution / ring LiDAR
  - Key finding: single-column conv ignores the ring topology (beam 63↔0); circular conv / circular-symmetric correlation respects it. [https://arxiv.org/pdf/2405.10793 ; https://link.springer.com/article/10.1007/s10994-022-06288-4]

### Turn 2 — generative/predictive aux + risk-aware speed (the untested fallbacks + the no-caution failure)
**Terms (why):** attack the diagnosed mechanism directly — force clutter into the representation
(aux prediction) and restore caution (risk/uncertainty-aware speed).
- auxiliary occupancy/collision prediction
  - Key finding: collision prediction used as an auxiliary task improves collision-free success; generative occupancy completion is an established planning aid. [https://arxiv.org/html/2502.13498 ; https://arxiv.org/pdf/1803.02007]
- risk-aware adaptive speed
  - Key finding: distributional RL estimates return-distribution uncertainty and adapts risk-tendency (caution/speed) to clutter — conceptual fix for the no-caution failure. [https://ar5iv.labs.arxiv.org/html/2203.14749]
- self-supervised future-scan prediction
  - Key finding: JEPA/occupancy-forecasting LiDAR aux generalizes to unseen environments; CAUTION — pure latent prediction can collapse without a grounded regression target (LAW). [https://arxiv.org/html/2602.12540v1 ; https://arxiv.org/pdf/2208.12602]

### Turn 3 — deepen the two strongest leads + confirm attention's angular-resolution edge
**Terms (why):** get concrete mechanics before handing to the brainstormer.
- LiCS deepened
  - Key finding: LiDAR→patches + learned positional embeddings → 3+3-layer transformer; clutter robustness via action-noise injection (σ=0.25); 91.67% vs 62.5% on hardest worlds; real-time on i3 CPU. [https://arxiv.org/html/2406.14947]
- Collision-prediction aux deepened
  - Key finding: separate LSTM collision predictor, prob concatenated into policy, self-supervised; +5.3% CF-SR full, but prediction-ALONE only +0.3% — the gain was training-side staging, not the bolt-on scalar. [https://arxiv.org/html/2502.13498]
- attention angular-resolution/generalization
  - Key finding: attention architecture generalizes best to unseen environments; thin obstacles need high angular resolution (gap-threading). [https://arxiv.org/html/2310.19670]

## Citations summary
- [arXiv 2310.19670] "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation in Dynamic Environments" — https://arxiv.org/html/2310.19670v2 — iter 1, 3
- [arXiv 2406.14947] "LiCS: Navigation using Learned-imitation on Cluttered Space" — https://arxiv.org/abs/2406.14947 (HTML: /html/2406.14947) — iter 1, 3
- [arXiv 2102.02127] "The Pitfall of More Powerful Autoencoders in Lidar-Based Navigation" — https://arxiv.org/abs/2102.02127 — iter 1
- [arXiv 2405.10793] "CCTNet: A Circular Convolutional Transformer Network for LiDAR-based Place Recognition" — https://arxiv.org/pdf/2405.10793 — iter 1
- [Springer 2022] "Circular-symmetric correlation layer" — https://link.springer.com/article/10.1007/s10994-022-06288-4 — iter 1
- [arXiv 2502.13498] "Improving Collision-Free Success Rate ... Two-Stage Training With Collision Prediction" — https://arxiv.org/html/2502.13498 — iter 2, 3
- [arXiv 1803.02007] "Occupancy Map Prediction Using Generative and Fully Convolutional Networks for Vehicle Navigation" — https://arxiv.org/pdf/1803.02007 — iter 2
- [arXiv 2203.14749] "Adaptive Risk-Tendency: Nano Drone Navigation in Cluttered Environments with Distributional RL" — https://ar5iv.labs.arxiv.org/html/2203.14749 — iter 2
- [PMC12431337] "Risk-Aware RL with Dynamic Safety Filter for Collision Risk Mitigation" — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12431337/ — iter 2
- [arXiv 2503.02111] "NavG: Risk-Aware Navigation in Crowded Environments" — https://arxiv.org/html/2503.02111v1 — iter 2
- [arXiv 2602.12540] "Self-Supervised JEPA-based World Models for LiDAR Occupancy Completion and Forecasting" — https://arxiv.org/html/2602.12540v1 — iter 2
- [arXiv 2208.12602] "The Foreseeable Future: Self-Supervised Learning to Predict Dynamic Scenes for Indoor Navigation" — https://arxiv.org/pdf/2208.12602 — iter 2

## Dead ends
- USPTO patent results ("light steering", "wide-view LIDAR with areas of special attention") on the attention/circular-conv queries — hardware patents, irrelevant to policy architecture.
- 3D LiDAR object-detection domain-gap papers (2402.17562, 2203.14956 LiDAR Distillation) — beam-density domain adaptation for detection, not navigation control; noted only as evidence that angular/beam density shifts are a known generalization hazard.
- "Episode-50 universal-failure mitigation" (§12.6 territory) — not searched as a standalone term; it is an internal cross-stream failure label with no public field analog, so web search cannot inform it. Flagged for the brainstormer to source from internal cards if pursued.

## For the brainstormer
- **Strongest single lever — a transformer / attention-over-beams BC LIDAR student (density-EQUIVARIANT).** This is the same vehicle as batch 1 (BC, LIDAR-only → immutable core MLP) but replaces the count-collapsing max+mean pool with per-beam tokens + attention, which §12.8 already calls the strongest head and which the field shows generalizes best to unseen environments. LiCS (arXiv 2406.14947) is a near-exact template: LiDAR→patches + learned positional embeddings → small (3+3-layer) transformer, 91.67% vs 62.5% on the hardest cluttered worlds, real-time on CPU. Falsifiable claim: an angular-structure-preserving transformer head beats the flat-MLP baseline MORE at OOD density (δ≥0.08) than in-distribution — the direct inverse of the batch-1 failure.
- **Cheap, mechanism-matched robustness recipe to pair with it:** Gaussian action-noise injection on the demos (LiCS σ=0.25) teaches near-collision recovery without DAgger — directly targets the collision-dominated failure on the existing demo set.
- **Generative/predictive auxiliary task (the untested batch-1 fallback) — but with a guardrail.** Collision-/occupancy-prediction aux forces the representation to encode obstacle structure (fixing count-blindness). HONEST CAVEAT from arXiv 2502.13498: a bolt-on collision-probability SCALAR alone gave ~+0.3%; the real +5.3% came from training-side staging. So propose it as a joint auxiliary HEAD shaping the shared representation, not a concatenated scalar, or it will likely be inert.
- **Risk-/uncertainty-aware adaptive speed is the higher-leverage but paradigm-shifting option.** Distributional-RL adaptive risk-tendency (arXiv 2203.14749) restores exactly the missing behavior — slow down / widen margin as clutter-driven uncertainty rises. Note this is an RL vehicle, not BC; legitimate for an anchorless "totally new" slot but higher-risk for a single-seed budget.
- **Capacity guardrail (corroborates batch 1):** "more powerful encoder ≠ better OOD nav" (arXiv 2102.02127) and the LAW representation-collapse note (latent prediction collapses without a grounded regression target). Whatever encoder/aux is chosen, the falsifiable target must be the OOD-relative retention delta (R), not raw expressiveness.
- **De-prioritize:** the full world-model (Dreamer) route — its published nav generalization leans on curriculum (§5 forbidden); and the "episode-50 universal-failure" territory has no field analog, so it would need internal-card sourcing rather than literature.
