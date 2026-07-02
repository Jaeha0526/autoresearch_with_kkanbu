# Websearch Report — Stream `d06`, Batch 1

**Stream**: d06 (hybrid — cross-paradigm combination / improvement)
**Batch**: 1
**Total iterations**: 2 (turn 1 = 3 searches; turn 2 = ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (WebFetch unavailable — see note)
**Cap hit**: no (kkanbu returned ENOUGH at turn 2, well under the 5-iteration cap)

> **WebFetch unavailable**: every WebFetch call in this environment was redirected to
> context-mode `ctx_fetch_and_index`, and those `ctx_*` tools (plus `ToolSearch`) are
> not registered. No deep-fetch was possible; findings rest on WebSearch result snippets,
> which were substantive. No fabricated content.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (mechanism-first, explicitly not benchmark numbers):
- "DAgger privileged teacher distillation out-of-distribution generalization navigation"
- "offline-to-online reinforcement learning fine-tuning distribution shift robot"
- "PointNet / attention LIDAR encoder density-invariant point cloud perception robot navigation"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: privileged-teacher→LIDAR-student distillation is transferable (RND-DAgger triggers expert correction only on OOD states), but a LIDAR-only student has a hard ceiling replicating a teacher that saw the full obstacle map. [cite: https://arxiv.org/html/2411.01894v1 ; https://www.alphaxiv.org/overview/2602.04942v1]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: offline→online for robot navigation is an established recent recipe, but naive online fine-tuning just re-fits the explored distribution; recovering density-invariant competence needs explicit constraint-relaxation + balanced/near-on-policy replay. [cite: https://arxiv.org/abs/2510.00466 ; https://arxiv.org/pdf/2107.00591 ; https://arxiv.org/pdf/2510.13358]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: self-attention / PointNet operators are invariant to input cardinality and permutation — natively robust to the *number* of LIDAR returns, i.e. the density axis — making a cardinality-invariant auxiliary head a structural (not coverage-based) density-invariance lever. [cite: https://arxiv.org/pdf/2310.19670 ; https://openaccess.thecvf.com/content_CVPRW_2019/papers/WAD/Paigwar_Attentional_PointNet_for_3D-Object_Detection_in_Point_Clouds_CVPRW_2019_paper.pdf]

### Turn 2 — ENOUGH
**kkanbu's verdict** (verbatim in [iteration_2.md](iteration_2.md)):
- Sufficient field grounding to hand the brainstormer a slot.
- **anchor_reference (primary)**: the **attention/perception-head** lever → paradigm stream
  closest to a permutation/cardinality-invariant LIDAR head. Among the five paradigm streams,
  the natural numeric anchor is the strongest LIDAR-architecture paradigm; kkanbu frames the
  primary lever as the auxiliary invariant head around the frozen core.
- **anchor_reference (secondary)**: **offline_rl** — disciplined offline→online with explicit
  constraint-relaxation + balanced replay, graded weighted toward high OOD densities.
- **Deprioritized**: privileged-teacher distillation as the *paradigm* d06 leans on (info-gap
  ceiling under LIDAR-only partial observation would mask the generalization being isolated);
  RND-DAgger's OOD-triggered intervention may fold in as a *component*, not the backbone.

## Citations summary
- [Sun et al. 2024] "Efficient Active Imitation Learning with Random Network Distillation (RND-DAgger)" — https://arxiv.org/html/2411.01894v1 (OpenReview: https://openreview.net/forum?id=GFgn2LprFR) — used in: iteration_1 Term 1
- "Privileged Information Distillation for Language Models" — https://www.alphaxiv.org/overview/2602.04942v1 — used in: iteration_1 Term 1
- "Integrating Offline Pre-Training with Online Fine-Tuning: an RL Approach for Robot Social Navigation" (2510.00466) — https://arxiv.org/abs/2510.00466 — used in: iteration_1 Term 2
- "Adversarial Fine-tuning in Offline-to-Online RL for Robust Robot Control" (2510.13358) — https://arxiv.org/pdf/2510.13358 — used in: iteration_1 Term 2
- [Lee et al. 2021] "Offline-to-Online RL via Balanced Replay" (2107.00591) — https://arxiv.org/pdf/2107.00591 — used in: iteration_1 Term 2
- "MOTO: Offline Pre-training to Online Fine-tuning for Model-based Robot Learning" (2401.03306) — https://arxiv.org/pdf/2401.03306 — used in: iteration_1 Term 2
- [Paigwar et al. CVPRW 2019] "Attentional PointNet for 3D Object Detection in Point Clouds" — https://openaccess.thecvf.com/content_CVPRW_2019/papers/WAD/Paigwar_Attentional_PointNet_for_3D-Object_Detection_in_Point_Clouds_CVPRW_2019_paper.pdf — used in: iteration_1 Term 3
- "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation in Dynamic Environments" (2310.19670) — https://arxiv.org/pdf/2310.19670 — used in: iteration_1 Term 3

## Dead ends
- None outright. Term 1 (privileged-teacher distillation) is not a dead end as a *component*,
  but kkanbu explicitly de-anchored it: the LIDAR-only student vs full-obstacle-map teacher
  information gap is a ceiling that would mask the generalization d06 is trying to isolate.
- WebFetch deep-reads could not be performed (tool unavailable); no term was abandoned for
  lack of results — every term returned usable sources.

## For the brainstormer
- **Anchor d06 on the auxiliary-perception-head lever as PRIMARY** and **offline_rl as
  SECONDARY** (kkanbu's explicit pick). The hybrid should be a *cross-paradigm transfer*, not
  architecture surgery on the immutable core: add a **cardinality/permutation-invariant
  auxiliary head** (PointNet/attention over the 64-beam ring) *around* the frozen [512,256,128]
  core so the policy structurally refuses to memorize 0.04 beam statistics.
- **The density-invariance bet is the training scheme + inductive bias, not data coverage.**
  Frame the hypothesis mechanistically: a cardinality-invariant head makes the invariant the
  solution the net settles into, vs an MLP that memorizes the training-density beam profile.
- **If d06 uses offline→online, discipline it with the field's caveat**: naive online fine-tuning
  re-fits the explored density. Require explicit constraint-relaxation + balanced/near-on-policy
  replay (cf. 2107.00591), and grade weighted toward high OOD densities (δ>0.04).
- **Do NOT make privileged-teacher→LIDAR-student distillation the backbone.** The information
  gap (teacher sees full obstacle map, student is LIDAR-only) is a hard partial-observability
  ceiling that would mask generalization. RND-DAgger's OOD-triggered expert intervention may be
  folded in as a *component* (e.g. an OOD-state trigger), not the paradigm.
- **Expected-falsification framing**: if a cardinality-invariant head does NOT widen the OOD-
  density survival margin over the referenced paradigm anchor(s), the result still teaches whether
  density-invariance is architecture-carried or training-scheme-carried — a genuine finding either way.
