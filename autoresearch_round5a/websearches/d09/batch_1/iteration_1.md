# Iteration 1 — Stream `d09`, Batch 1

> NOTE: This file replaces a prior stale/blocked attempt. This run genuinely
> reached kkanbu (profile `scientist`, `learn=False`, fresh session
> `03cd04e0-b908-4dd8-bb49-6e50702a3c0b`, graph confidence 0.813 /
> llm_confidence 0.83, not flagged). WebFetch unavailable this run —
> WebSearch summaries only.

## kkanbu's request (verbatim)

> I favor (c), generative obstacle prediction as an auxiliary task — but only if
> we frame it as a mechanism test, not a capacity add. Here's my reasoning. Open
> question 1 asks which territory has the cleanest *mechanistic* story for OOD
> density survival, and open question 2 is exactly my Chollet worry stated back
> to me: does a predictive auxiliary buy genuine generalization or just model
> enough to mask it. That tension is the whole point — I won't pick a territory
> that can only win by coverage. World models (a) and a transformer backbone (b)
> are mostly capacity plays; they're the seductive 'it just modeled enough
> variety' explanation I deliberately design controls to strip away, and under a
> single fixed training density with no curriculum I'd struggle to tell a
> learned invariant circuit from sheer representational slack. (d) is explicitly
> solved-but-instrumented, and I see no specific reason to reopen it beyond the
> action-history fix. Generative obstacle prediction is the one where I can
> articulate a falsifiable mechanism: if the policy is forced to predict the
> *local geometric structure* of obstacle arrangements rather than memorize a
> density, that's a structural prior that should transfer to denser forests by
> construction — and crucially, it's isolable as a single-variable A/B vs the
> LIDAR-Attention + action-history baseline, which answers open question 3. The
> falsification is clean: toggle the prediction head, hold everything else
> fixed, and the dense-density composite must move or the hypothesis dies.
>
> Before the brainstormer commits, I want three searches to harden whether this
> is invariance or coverage: (1) 'self-supervised future occupancy prediction
> auxiliary task reinforcement learning generalization', (2) 'auxiliary
> prediction objective out-of-distribution robustness vs representational
> capacity ablation', (3) 'LIDAR point cloud local geometry prediction
> navigation generalization density'. The first two are specifically to find
> prior work that already disentangles predictive-auxiliary gains from mere
> coverage — if someone has run that ablation, it tells me whether my
> mechanistic story holds or whether I'm about to fall for the neat-filing trap.

**Decision**: territory (c) — generative obstacle prediction as an auxiliary
task, framed as predicting **local geometric structure** of obstacle
arrangements (NOT density). kkanbu explicitly rejects (a) world models and
(b) transformer backbone as capacity plays, and (d) perceptual-symmetry as
already solved-but-instrumented with no specific reason to reopen. The
local-geometry framing is what keeps (c) DISTINCT from d08 (which owns
density-invariant *representation* / density-reweighting), since predicting
obstacle-arrangement geometry is a structural-prior auxiliary, not a
density-reweighted encoder.

## Search terms used (kkanbu-offered, all 3 run; no truncation)
1. "self-supervised future occupancy prediction auxiliary task reinforcement learning generalization"
2. "auxiliary prediction objective out-of-distribution robustness vs representational capacity ablation"
3. "LIDAR point cloud local geometry prediction navigation generalization density"

## Findings

### Term 1: "self-supervised future occupancy prediction auxiliary task RL generalization"
- [Ni et al. 2024] "When does Self-Prediction help? Understanding Auxiliary Tasks in RL" — gives analytically tractable notions of distractions/observation functions to PREDICT when latent self-prediction vs reconstruction help as auxiliary tasks; directly the invariance-vs-coverage diagnostic kkanbu wants. URL: https://arxiv.org/html/2406.17718
- [2024] "Learning Future Representation with Synthetic Observations for Sample-efficient RL" — future-representation auxiliary from synthetic observations; sample-efficiency framing. URL: https://arxiv.org/pdf/2405.11740
- [AAAI 2022] "Generalizing RL through Fusing Self-Supervised Learning" (SIM) — shared encoder + self-supervised loss as intrinsic reward promotes generalization. URL: https://ojs.aaai.org/index.php/AAAI/article/view/20847/20606
- [2016] "Loss is its own Reward: Self-Supervision for RL" — early canonical self-supervised auxiliary-loss-in-RL reference. URL: https://arxiv.org/pdf/1612.07307

### Term 2: "auxiliary prediction objective OOD robustness vs representational capacity ablation"
- [Fang et al. 2023] "Predictive auxiliary objectives in deep RL mimic learning in the brain" — KEY: models WITH a predictive auxiliary objective learn even with SMALLER representational-capacity bottlenecks; ablation over component size disentangles predictive-gain from capacity. Direct evidence the mechanism is separable from slack. URL: https://arxiv.org/pdf/2310.06089
- [Xie et al. 2020] "In-N-Out: Pre-Training and Self-Training using Auxiliary Information for OOD Robustness" — auxiliary OUTPUTS as a pretraining task measurably improve OOD error. URL: https://arxiv.org/pdf/2012.04550
- [Hendrycks et al. 2019] "Using Self-Supervised Learning Can Improve Model Robustness and Uncertainty" — self-supervised auxiliary improves robustness/uncertainty; classic ablation reference. URL: https://arxiv.org/pdf/1906.12340

### Term 3: "LIDAR point cloud local geometry prediction navigation generalization density"
- [2025] "GBlobs: Explicit Local Structure via Gaussian Blobs for Improved Cross-Domain LiDAR 3D Detection" — KEY: LOCAL features force the model to learn object SHAPE independent of global position, reducing sensitivity to rigid transforms and improving generalization to new domains. Template for "local-geometry prediction as a density-robust structural prior" that is DISTINCT from density-reweighting. URL: https://arxiv.org/pdf/2503.08639
- [2024] "ATPPNet: Attention based Temporal Point cloud Prediction Network" — predicts FUTURE point clouds; concrete generative-obstacle-prediction template (temporal LIDAR forecasting head). URL: https://arxiv.org/pdf/2401.17399
- [2020] "Deep Learning for LiDAR Point Clouds in Autonomous Driving: A Review" — survey context on local-geometry descriptors (density, curvature, roughness). URL: https://arxiv.org/pdf/2005.09830

## Interpretation (1-3 sentences)
kkanbu chose territory (c) generative obstacle prediction but only as a
*mechanism test* — predict local obstacle GEOMETRY (not density), which keeps it
distinct from d08 and gives a single-variable toggle-the-head A/B falsifier. The
field directly supplies the disentangling evidence kkanbu asked for: predictive
auxiliaries can carry generalization with SMALLER capacity (arXiv 2310.06089) and
there is a formal account of WHEN self-prediction helps (arXiv 2406.17718), while
GBlobs (arXiv 2503.08639) shows local-structure features generalize across
domains/densities by construction.
