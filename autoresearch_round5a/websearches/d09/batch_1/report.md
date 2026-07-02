# Websearch Report — Stream `d09`, Batch 1

**Stream**: d09
**Batch**: 1
**Total iterations**: 2 (turn 1 = territory pick + 3 searches; turn 2 = ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (WebFetch unavailable this run — WebSearch summaries only)
**Cap hit**: no (stopped on ENOUGH at turn 2, not the 5-iteration cap)
**kkanbu unreachable events**: 0 (kkanbu REACHABLE this run; profile `scientist`; learn=False; single reused session `03cd04e0-b908-4dd8-bb49-6e50702a3c0b`)

> Provenance note: this report REPLACES a prior stale d09/batch_1 attempt that
> had committed to territory (d) (perceptual-symmetry hysteresis). This genuine
> re-fire reached kkanbu, which under a fresh session chose territory (c)
> instead. The earlier files are superseded.

## Conversation trace with kkanbu

### Turn 1 — territory selection + hardening searches
**kkanbu asked for**: it picked territory **(c) generative obstacle prediction**
(framed as predicting LOCAL obstacle GEOMETRY, not density — keeping it distinct
from d08's density-invariance), explicitly rejecting (a) world models and (b)
transformer backbone as capacity plays and (d) perceptual-symmetry as
solved-but-instrumented. It then requested 3 hardening searches:
- self-supervised future occupancy prediction auxiliary task RL generalization
- auxiliary prediction objective OOD robustness vs representational capacity ablation
- LIDAR point cloud local geometry prediction navigation generalization density

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: formal account of WHEN self-prediction helps as an RL auxiliary. [cite: https://arxiv.org/html/2406.17718]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: a predictive auxiliary carries generalization at SMALLER capacity — disentangles predictive-gain from slack. [cite: https://arxiv.org/pdf/2310.06089]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: local-geometry features generalize cross-domain (GBlobs); temporal LIDAR-prediction head template (ATPPNet). [cite: https://arxiv.org/pdf/2503.08639 , https://arxiv.org/pdf/2401.17399]

### Turn 2 — closure
**kkanbu asked for**: nothing further — replied **ENOUGH**. Greenlit the d09
predictive/generative obstacle-geometry auxiliary, with a non-negotiable design
constraint: the result only counts with a **capacity-matched ablation** (toggle
the predictive objective while holding representational slack fixed) plus an
OOD-density-sweep falsifier. (Verbatim in [iteration_2.md](iteration_2.md).)

## Citations summary
- [Ni et al. 2024] "When does Self-Prediction help? Understanding Auxiliary Tasks in RL" — https://arxiv.org/html/2406.17718 — used in: iteration_1 (Term 1)
- "Learning Future Representation with Synthetic Observations for Sample-efficient RL" — https://arxiv.org/pdf/2405.11740 — used in: iteration_1 (Term 1)
- [AAAI 2022] "Generalizing RL through Fusing Self-Supervised Learning" (SIM) — https://ojs.aaai.org/index.php/AAAI/article/view/20847/20606 — used in: iteration_1 (Term 1)
- "Loss is its own Reward: Self-Supervision for RL" (2016) — https://arxiv.org/pdf/1612.07307 — used in: iteration_1 (Term 1)
- [Fang et al. 2023] "Predictive auxiliary objectives in deep RL mimic learning in the brain" — https://arxiv.org/pdf/2310.06089 — used in: iteration_1 (Term 2) [DECISIVE — capacity disentangling]
- [Xie et al. 2020] "In-N-Out: Pre-Training and Self-Training using Auxiliary Information for OOD Robustness" — https://arxiv.org/pdf/2012.04550 — used in: iteration_1 (Term 2)
- [Hendrycks et al. 2019] "Using Self-Supervised Learning Can Improve Model Robustness and Uncertainty" — https://arxiv.org/pdf/1906.12340 — used in: iteration_1 (Term 2)
- [2025] "GBlobs: Explicit Local Structure via Gaussian Blobs for Cross-Domain LiDAR 3D Detection" — https://arxiv.org/pdf/2503.08639 — used in: iteration_1 (Term 3)
- [2024] "ATPPNet: Attention based Temporal Point cloud Prediction Network" — https://arxiv.org/pdf/2401.17399 — used in: iteration_1 (Term 3)
- [2020] "Deep Learning for LiDAR Point Clouds in Autonomous Driving: A Review" — https://arxiv.org/pdf/2005.09830 — used in: iteration_1 (Term 3)

## Dead ends
- None this run. All 3 kkanbu-offered terms returned usable, on-topic results;
  kkanbu closed on ENOUGH at turn 2 without requesting further searches.

## For the brainstormer
- **Committed territory: (c) generative / predictive obstacle-GEOMETRY auxiliary**
  around the frozen (512,256,128) core MLP (§12.8 keeps auxiliary modules free).
  kkanbu explicitly RULED OUT world models (a), transformer backbone (b) as
  capacity plays, and perceptual-symmetry hysteresis (d) as solved-but-
  instrumented. Do NOT propose those.
- **Distinctness from d08 (load-bearing)**: frame the auxiliary as predicting
  the LOCAL GEOMETRIC STRUCTURE / arrangement of obstacles (e.g. future/occluded
  LIDAR-occupancy or local point-geometry), NOT a density-invariant or
  density-reweighted encoder. d08 owns density-invariance; d09 owns
  predictive-local-geometry-as-structural-prior. GBlobs (2503.08639) is the
  "local structure → cross-domain generalization" precedent; ATPPNet
  (2401.17399) is a concrete temporal-LIDAR-prediction head template.
- **kkanbu's NON-NEGOTIABLE design constraint**: the A/B must be a
  **CAPACITY-MATCHED ablation** — toggle the predictive objective ON/OFF while
  holding representational slack (parameter count / latent width) FIXED — so a
  dense-density gain attributes to the predictive *mechanism*, not extra
  capacity. This is the Chollet "it just modeled enough" guard. Fang 2023
  (2310.06089) is the precedent that predictive auxiliaries carry generalization
  at smaller capacity; use its ablation shape.
- **Sharp falsifier (the anchorless bar / card `expected_falsification`)**: with
  the predictive head toggled and everything else fixed, the OOD dense-density
  composite (weighted densities 0.08–0.16) MUST move, or the predictive-prior
  hypothesis is dead. Single-variable A/B vs the LIDAR-Attention + action-history
  baseline under the immutable single-density (δ=0.04) / no-curriculum control.
- **Mechanistic-conditions check**: Ni 2024 (2406.17718) gives a formal account
  of WHEN self-prediction helps vs reconstruction — use it to argue a priori why
  the predictive head should help here, not just hope it does.
