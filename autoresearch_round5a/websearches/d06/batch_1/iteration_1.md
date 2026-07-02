# Iteration 1 — Stream `d06`, Batch 1

## kkanbu's request
(verbatim, session ad257ca0-a390-446c-9815-b67504e173f6, turn 1)

"Three terms, chosen to chase mechanism rather than benchmark numbers — because a hybrid I can't explain mechanistically isn't a result I'd trust. (1) "DAgger privileged teacher distillation out-of-distribution generalization navigation" — this hits the cross-paradigm transfer I care most about: taking the privileged_rl teacher mechanism and relabeling it into BC/offline paradigms, which directly attacks both the pil_control vy=0 artifact and the success-filtered demo cap. (2) "offline-to-online reinforcement learning fine-tuning distribution shift robot" — to ground the offline_rl plateau-breaking suggestion in what the field actually finds about whether online fine-tuning recovers density-invariant competence or just re-fits the training density. (3) "PointNet / attention LIDAR encoder density-invariant point cloud perception robot navigation" — because my one allowed lever here is the auxiliary perception head, and I want to know whether an architecture that's natively invariant to point-cloud density (rather than memorizing the 0.04 distribution) is what transfers. I'd weight that third one carefully though — my real bet is that the training scheme, not the architecture, induces the invariant circuit, so I'm searching architecture mainly to see if density-invariance is a property a head can carry across paradigms. I do NOT have enough field-grounded specifics to hand the brainstormer a slot yet — these searches exist precisely to denoise my paradigm priors before I commit, and with no sibling results in batch 1 I'd be overreaching to propose a mechanism on priors alone."

## Search terms used
1. "DAgger privileged teacher distillation out-of-distribution generalization navigation"
2. "offline-to-online reinforcement learning fine-tuning distribution shift robot"
3. "PointNet attention LIDAR encoder density-invariant point cloud perception robot navigation"

## Note on WebFetch
WebFetch is unavailable in this environment: every call is redirected to context-mode
`ctx_fetch_and_index`, and those ctx_* tools are not registered (and ToolSearch is
disabled), so no deep-fetch could be performed. Findings below are drawn from the
WebSearch result snippets, which were substantive. This is noted in report.md top matter.

## Findings

### Term 1: "DAgger privileged teacher distillation out-of-distribution generalization navigation"
- [Sun et al. 2024] "Efficient Active Imitation Learning with Random Network Distillation (RND-DAgger)" — uses a learned state-based OOD measure (RND) to trigger expert intervention only on OOD states, limiting expert queries while correcting distribution shift in goal-conditioned navigation BC. URL: https://arxiv.org/html/2411.01894v1 (also https://openreview.net/forum?id=GFgn2LprFR)
- [search synthesis] DAgger as online distillation: iteratively aggregates student-rollout states with teacher-corrected actions, mitigating the distributional shift that plain BC suffers OOD — the mechanism directly addressing the pil_control / pil_trajectory train-distribution-only fit. URL: (synthesized from result set)
- [2602.04942] "Privileged Information Distillation" — distilling a privileged-info teacher into a student that lacks that info; the core privileged_rl→student transfer pattern. URL: https://www.alphaxiv.org/overview/2602.04942v1
- Key caveat surfaced: a DAgger student lacking the teacher's privileged info (full obstacle map here) struggles to fully replicate teacher actions under partial (LIDAR-only) observation — the central tension for a privileged-teacher→LIDAR-student hybrid.

### Term 2: "offline-to-online reinforcement learning fine-tuning distribution shift robot"
- [2510.00466] "Integrating Offline Pre-Training with Online Fine-Tuning: an RL Approach for Robot Social Navigation" — directly instantiates offline→online for navigation; pretrain offline then fine-tune online while managing distribution shift. URL: https://arxiv.org/abs/2510.00466
- [2510.13358] "Adversarial Fine-tuning in Offline-to-Online RL for Robust Robot Control" — adds adversarial perturbation during the online phase to harden the policy against distribution shift / robustness gaps. URL: https://arxiv.org/pdf/2510.13358
- [Nair et al. / AWAC; Lee et al. 2021 balanced replay 2107.00591] "Offline-to-Online RL via Balanced Replay" — the canonical failure mode: early online fine-tuning DEGRADES due to offline/online state-action distribution shift; fixes = balanced/near-on-policy replay, relaxed policy constraints, uncertainty penalties. URL: https://arxiv.org/pdf/2107.00591
- [2401.03306] "MOTO: Offline Pre-training to Online Fine-tuning for Model-based Robot Learning" — model-based O2O variant. URL: https://arxiv.org/pdf/2401.03306
- Mechanistic signal: the field consensus is that naive online fine-tuning re-fits whatever distribution it explores; recovering *density-invariant* competence needs explicit constraint-relaxation + replay balancing, NOT just "add online steps." Relevant to whether offline_rl→online would recover OOD-density survival vs just re-fit δ=0.04.

### Term 3: "PointNet attention LIDAR encoder density-invariant point cloud perception robot navigation"
- [Paigwar et al. CVPRW 2019] "Attentional PointNet for 3D Object Detection in Point Clouds" — PointNet + attention on attended sub-regions of a cloud. URL: https://openaccess.thecvf.com/content_CVPRW_2019/papers/WAD/Paigwar_Attentional_PointNet_for_3D-Object_Detection_in_Point_Clouds_CVPRW_2019_paper.pdf
- [arxiv 2310.19670] "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation in Dynamic Environments" — attention over LIDAR for local obstacle avoidance + high-level planner guidance. URL: https://arxiv.org/pdf/2310.19670
- Mechanistic signal (key): self-attention operators are **invariant to cardinality and permutation** of input — i.e. natively robust to the number of points/returns, which is exactly the density axis. Supports the hypothesis that a permutation/cardinality-invariant head (PointNet/attention) is a density-invariance lever, as opposed to an MLP that memorizes the 0.04 beam statistics. URL: (synthesized; consistent across 2310.19670 + Attentional PointNet)
- Caveat kkanbu pre-registered: it suspects the *training scheme*, not the architecture, induces the invariant circuit — so architecture is a hypothesis to test, not a presumed win.

## Interpretation (1-3 sentences)
All three branches returned field-grounded mechanisms: (1) DAgger/RND-DAgger gives a
concrete privileged-teacher→LIDAR-student transfer that attacks the BC train-distribution
fit, but with a known partial-observability ceiling; (2) offline→online for robot navigation
is an established, recently-published recipe whose central caveat is that naive fine-tuning
re-fits the explored distribution unless balanced-replay / relaxed-constraint methods are used;
(3) cardinality/permutation-invariant LIDAR heads (PointNet/attention) are a plausible
density-invariance lever, though possibly subordinate to the training scheme. These denoise the
priors enough that a second turn should let kkanbu either converge or pick one mechanism to deepen.
