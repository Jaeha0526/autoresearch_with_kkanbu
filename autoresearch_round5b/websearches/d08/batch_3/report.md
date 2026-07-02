# Websearch Report — Stream `d08` (totally-new, anchorless), Batch 3

**Stream**: d08
**Batch**: 3
**Total iterations**: 2 (ENOUGH declared)
**Total WebSearch calls**: 6
**Total WebFetch calls**: 4 (2 failed: Schubert PDF binary-unparseable, alphaXiv 403; recovered via search snippets / arXiv abstract)
**Cap hit**: no

Context: d08 is anchorless — bar = card `expected_falsification` clause, not a
composite anchor. B1 (density-INVARIANT max+mean pool) FALSIFIED, OOD retention
R=0.611. B2 (density-EQUIVARIANT attention-over-beams, per-beam tokens, no
pooling) CONFIRMED at 3 seeds, R=0.821 (+21pp). B2 MECHANISM: the win is
angular-resolution-preserved, proximity-scaled YAW STEERING off the UNPOOLED
64-beam profile — NOT speed-caution (vx pinned ~0.75) and NOT the attention
weighting itself (polarity seed-interchangeable). Load-bearing property =
PRESERVED PER-BEAM ANGULAR STRUCTURE handed unpooled to the immutable core.
Batch-3 design target = single-variable NECESSITY ABLATION: is self-attention
required, or does any non-pooling, structure-preserving encoder recover R≈0.82?

## Search trace

### Turn 1 — necessity-ablation theory (3 candidate-encoder literatures)
**Terms chosen** (and why): map the three candidate encoders to literature —
ring-equivariant circular conv (beam 63↔0), direct attention-vs-conv LiDAR-nav
ablations, and the broad "attention not necessary" token-mixing result.
- "circular convolution 1D ring lidar scan shift-equivariant navigation policy"
- "attention vs convolution ablation lidar navigation is self-attention necessary"
- "MLP-Mixer token mixing attention not necessary ablation"

**Search resolution**: → [see iteration_1.md](iteration_1.md)
- Key finding 1: Circular conv on a 360°/1D-ring is the established, minimal fix
  for shift-equivariance on the beam-63↔0 ring; standard conv + zero-pad is NOT
  equivariant at the wraparound. [cite: Schubert 2019 tu-chemnitz schubert19_IV.pdf ; CCTNet arXiv 2405.10793 ; DeepRING arXiv 2210.11029]
- Key finding 2: In vision, attention and convolution are COMPLEMENTARY /
  interchangeable (share heavy 1×1-conv compute); self-attention can be replaced
  by conv and vice-versa. [cite: ACmix CVPR 2022 ; Attentive Convolution arXiv 2510.20092]
- Key finding 3: "convolution and attention are both SUFFICIENT but NEITHER is
  NECESSARY"; ViT effectiveness owes more to PATCH/TOKEN EMBEDDING than to
  self-attention; a circulant (ring-structured) token-mixing MLP matches attention
  with fewer params. [cite: MLP-Mixer arXiv 2105.01601 ; Rethinking Token-Mixing arXiv 2106.14882 ; RaftMLP arXiv 2108.04384]

### Turn 2 — concrete conv-for-control template + secondary closed-loop lever
**Terms chosen** (and why): ground the circular-CNN candidate with a deployed
1D-CNN-for-LiDAR-control design, and source the SECONDARY lever (B2 gap-2: ID
seed-variance from goal→yaw gain, invisible to val-loss).
- "behavior cloning validation loss does not predict closed-loop performance checkpoint selection"
- "1D convolutional neural network lidar reactive navigation obstacle avoidance steering"
- "imitation learning compounding error covariate shift policy curvature heading drift"

**Search resolution**: → [see iteration_2.md](iteration_2.md)
- Key finding 1: Closed-loop BC success is UNCORRELATED with validation loss but
  correlates with training loss / validation ACTION error across checkpoints; BC
  failures (compounding drift, mode-averaging, SEED/init sensitivity) are
  systematic. [cite: abc.bot / RB2 arXiv 2203.08098 ; neo-x BC blog 2026]
- Key finding 2: A field-standard reactive LiDAR encoder = 1–2 1D-conv layers →
  FC MLP → steering; real-time, low-risk. Only project tweak = circular padding.
  [cite: arXiv 2509.08095 ; arXiv 2102.08758]
- Key finding 3: DART action-noise injection / "Three Regimes of Covariate Shift"
  target compounding-error wander; CAVEAT — DART needs collection-time noise
  (re-collection disallowed), so use train-time OBSERVATION noise instead
  (LiCS σ=0.25, §5-clean). [cite: Laskey 2017 DART ; Spencer 2021 arXiv 2102.02872]

## Citations summary
- [Schubert 2019] "Circular CNNs for Panoramic Images and Laser Data" (IV 2019) — https://www.tu-chemnitz.de/etit/proaut/publications/schubert19_IV.pdf — iter 1
- [arXiv 2405.10793] CCTNet (circular conv place recognition) — https://arxiv.org/pdf/2405.10793 — iter 1
- [arXiv 2210.11029] DeepRING (roto-translation-invariant ring repr) — https://arxiv.org/pdf/2210.11029 — iter 1
- [arXiv 2510.20092] Attentive Convolution (attention↔conv unification) — https://arxiv.org/html/2510.20092v1 — iter 1
- [CVPR 2022] ACmix "On the Integration of Self-Attention and Convolution" — https://openaccess.thecvf.com/content/CVPR2022/papers/Pan_On_the_Integration_of_Self-Attention_and_Convolution_CVPR_2022_paper.pdf — iter 1
- [arXiv 2310.19670] "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation" — https://arxiv.org/html/2310.19670v2 — iter 1, 2
- [arXiv 2105.01601] MLP-Mixer — https://ar5iv.labs.arxiv.org/html/2105.01601 — iter 1
- [arXiv 2106.14882] "Rethinking Token-Mixing MLP" (Circulant Channel-Specific) — https://arxiv.org/abs/2106.14882 — iter 1
- [arXiv 2108.04384] RaftMLP "How Much Can Be Done Without Attention?" — https://arxiv.org/pdf/2108.04384 — iter 1
- [abc.bot] "Scalable Behavior Cloning" (val-loss↔closed-loop) — https://abc.bot/ — iter 2
- [arXiv 2203.08098] RB2 robotic manipulation benchmarking — https://arxiv.org/pdf/2203.08098 — iter 2
- [neo-x 2026] "Behavioral Cloning Breaks in Predictable Ways" — https://neo-x.github.io/blog/2026/02/21/behaviour-cloning-blog-post.html — iter 2
- [arXiv 2509.08095] "Real-Time Obstacle Avoidance Using CNN-Based Sensor Fusion" — https://arxiv.org/html/2509.08095v1 — iter 2
- [arXiv 2102.08758] "Autonomous Navigation in Dynamic Environments: DL Approach" — https://arxiv.org/pdf/2102.08758 — iter 2
- [Laskey 2017] DART noise injection — http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf — iter 2
- [Spencer 2021] "Feedback in IL: Three Regimes of Covariate Shift" — https://arxiv.org/pdf/2102.02872 — iter 2

## Dead ends
- Schubert PDF and alphaXiv (Rethinking Token-Mixing overview) failed to fetch
  (binary PDF / HTTP 403) — content recovered from search snippets + the arXiv
  abstract page (2106.14882); claims attributed conservatively.
- The 16-checkpoint "val-loss uncorrelated" statistic came from the search engine
  aggregate, not a single confirmed URL line — attributed to the BC-evaluation
  cluster (abc.bot / RB2) and flagged as aggregate, not a verbatim single-source quote.
- 3D LiDAR place-recognition rotation-equivariance papers (GMR-Conv, RotaTouille,
  DeepRING) are about full-rotation INVARIANCE for localization, not control —
  only the circular-padding mechanism transfers; their invariance goal would
  re-introduce B1's count-blindness if copied wholesale.

## For the brainstormer
- **The necessity ablation is well-supported by the field: attention is very
  likely NOT specifically necessary.** Vision results are explicit — attention
  and convolution are interchangeable (ACmix, Attentive Convolution), and
  "neither conv nor attention is necessary" if token structure is preserved
  (MLP-Mixer / RaftMLP), with effectiveness attributed to the TOKEN EMBEDDING
  (≈ B2's per-beam tokenization), not the mixing operator. This is the field
  analog of B2's seed-interchangeable attention polarity.
- **Design the ablation as a mixing-locality ladder, since the field says the
  variable that matters is structure-preservation, not the operator:**
  (i) per-beam shared MLP, NO pooling = ZERO cross-beam mixing (tests pure
  non-pooling); (ii) CIRCULAR 1D-CNN = LOCAL ring mixing (beam 63↔0 wraparound,
  §12.8); (iii) B2 attention = GLOBAL mixing (reference). If (i) already recovers
  R≈0.82, non-pooling alone is the mechanism; if R needs (ii)/(iii), cross-beam
  mixing is doing real gap-reasoning.
- **Circular CNN is the lowest-risk non-attention arm.** 1–2 1D-conv layers →
  the immutable (512,256,128) core is a deployed, real-time reactive-nav design
  (2509.08095, 2102.08758); the ONLY project-specific requirement is CIRCULAR
  padding (standard zero-pad breaks shift-equivariance at the beam 63↔0 seam —
  Schubert/CCTNet). Keep it small per the batch-1/2102.02127 capacity guardrail
  (more capacity ≠ better OOD; a SIMPLER encoder matching attention is the
  positive result we want).
- **Falsification framing carries over cleanly:** bar = does the non-attention
  encoder's R exceed B1's 0.611 by ≥+10pp AND fall within seed-noise of B2's
  0.821? Two-sided: R≈0.82 → attention inessential, structure-preservation is the
  mechanism; R→0.611 → cross-beam attention is load-bearing.
- **Secondary lever (B2 gap-2, ID seed-variance) — cheap and §5-clean:** the
  ~20pp ID spread is a goal→yaw gain operating-point that val-loss cannot see;
  the field fix is CLOSED-LOOP checkpoint selection (select on a closed-loop ID
  rollout metric or validation ACTION error, NOT best val-loss — abc.bot/RB2,
  neo-x). Pair with TRAIN-TIME observation-noise augmentation (LiCS σ=0.25) to
  damp open-space wander. AVOID DART-style collection-time noise — it needs
  re-collection, which §5 forbids for d08 demos.
- **Do NOT copy place-recognition rotation-INVARIANT designs** (DeepRING,
  GMR-Conv): their goal is full-rotation invariance for localization, which would
  re-collapse the angular structure into B1's count-blindness. Take only the
  circular-padding mechanism, not the invariance objective — d08 wants
  EQUIVARIANCE, not invariance.
