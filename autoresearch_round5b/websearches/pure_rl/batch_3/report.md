# Websearch Report — Stream `pure_rl`, Batch 3

**Stream**: pure_rl
**Batch**: 3
**Total iterations**: 3
**Total WebSearch calls**: 9
**Total WebFetch calls**: 4 (3 usable: arXiv 2508.07941, arXiv 2007.04561, arXiv 2310.19670; 1 unusable: ScienceDirect S2210970624000234 returned HTTP 403)
**Cap hit**: no (stopped at ENOUGH, iteration 3 of 5)

## Search trace

### Turn 1 — lever (a): anticipatory / TTC horizon-extension
**Terms chosen** (and why): B2's pinned mechanism is a FIXED ~1.1m reactive horizon; lever (a) extends it via a speed-scaled TTC / predicted-occupancy trigger. Batch_2 confirmed TTC shaping exists but not the speed-scaling / earlier-braking point.
- "time-to-collision reward shaping RL speed-scaled braking dense obstacle nav" -> [iteration_1.md]
  - Key finding: expected collision TIME beats distance-to-obstacle because it folds relative velocity into the risk -> a TTC gate auto-scales braking onset with speed (fixes B2's fixed gate). [Tfresh, AAMAS 2023] https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- "predicted future occupancy anticipatory collision avoidance RL reaction horizon" -> [iteration_1.md]
  - Key finding: anticipating future positions enables avoidance "sooner than purely distance-based reactive methods" with significant collision decrease. [arXiv 2508.07941] https://arxiv.org/abs/2508.07941
- "predictive vs reactive collision avoidance high obstacle density RL" -> [iteration_1.md]
  - Key finding (round-thesis corroboration): proximity-only 2D-LIDAR reactive sensing yields oscillatory/jerky failure at high density; richer anticipatory sensing is the prescribed fix. [arXiv 2010.14838] https://arxiv.org/pdf/2010.14838

### Turn 2 — lever (b): perception-head transfer into PPO
**Terms chosen** (and why): lever (b) folds d08-B2's attention head into PPO. Probe whether aux prediction heads + learned attention heads improve PPO nav GENERALIZATION, and how a pretrained IL encoder transfers into RL.
- "auxiliary task RL representation generalization PPO navigation prediction head" -> [iteration_2.md]
  - Key finding: prediction-based aux heads on a shared belief module (DD-PPO) improve BOTH sample efficiency AND generalization; on-policy aux works with PPO. [Ye et al. 2021] https://arxiv.org/pdf/2007.04561
- "attention encoder pretrained IL transfer to RL fine-tune PPO" -> [iteration_2.md]
  - Key finding: transfer is typically STAGED (freeze policy / fine-tune encoder, or frozen encoder + RL head); an attention encoder + PPO gives more stable convergence + lower reward variance. [arXiv 2510.23148] https://arxiv.org/html/2510.23148v1
- "self-attention lidar perception head DRL OOD generalization obstacle density" -> [iteration_2.md]
  - Key finding: angular-sector LIDAR attention feature-extractor feeding actor-critic = best-in-class cluttered sim-to-sim GENERALIZATION (79.2% vs 78.4%; +5.7pp from attention ablation); "selective perception of collision-relevant sectors" (= d08-B2's clutter-sensitive head). [arXiv 2310.19670] https://arxiv.org/html/2310.19670v2

### Turn 3 — design risk (over-caution) + a<->b bridge
**Terms chosen** (and why): B2 part 7 / falsification clause warn horizon-extension risks over-caution (rising timeout / freezing). Probe how to add anticipation without freezing, TTC-threshold selection, and the predictive-occupancy auxiliary head bridging (a) and (b).
- "freezing robot problem over-conservative RL reward shaping dense nav timeout avoid" -> [iteration_3.md]
  - Key finding: potential-based shaping (policy-invariant) + density-adaptive scaling keeps FREEZING <1% AND goal-reaching >98% OOD — anticipatory caution WITHOUT the timeout penalty. [arXiv 2603.06729] https://arxiv.org/html/2603.06729
- "TTC threshold lookahead horizon how far ahead brake static obstacles" -> [iteration_3.md]
  - Key finding (lower-confidence, ADAS patents): use a SOFT/MULTI-STAGE TTC trigger (warning TTCw vs actuation TTCa), and shorten the horizon when turning vs straight — graded ramp beats a hard gate. https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12236786
- "occupancy prediction auxiliary loss anticipatory navigation static cluttered RL" -> [iteration_3.md]
  - Key finding: a geometry/occupancy-prediction auxiliary loss backpropagated INTO the policy (UNREAL-style) builds an anticipatory representation around the core — the clean in-scope a<->b bridge. [US11074481] https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11074481

## Citations summary (deduplicated)
- [Tang et al., AAMAS 2023] TTC-force Reward Shaping (Tfresh) — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iter 1
- [arXiv 2203.10229] Reciprocal Velocity-Obstacle shaped rewards — https://arxiv.org/pdf/2203.10229 — iter 1
- [Nature Sci Rep 2025] Reward design for generalizable DRL racing — https://www.nature.com/articles/s41598-025-27702-6 — iter 1
- [arXiv 2508.07941] DRL anticipatory reward (LSTM next-position) collision avoidance — https://arxiv.org/abs/2508.07941 — iter 1 (fetch verified)
- [ScienceDirect S2210970624000234] DRL predictive auxiliary task, train collision avoidance — https://www.sciencedirect.com/science/article/abs/pii/S2210970624000234 — iter 1 (paywalled 403; title/abstract only)
- [MDPI Electronics 14/22/4446] Predictive Risk-Aware RL using Safety Potential — https://www.mdpi.com/2079-9292/14/22/4446 — iter 1
- [arXiv 2108.10585] Spatiotemporal Occupancy Grid Maps for nav — https://arxiv.org/pdf/2108.10585 — iter 1
- [arXiv 2010.14838] Dynamically-feasible DRL policy in dense crowds — https://arxiv.org/pdf/2010.14838 — iter 1
- [ScienceDirect S2213846324002359] DRL proactive obstacle avoidance for HRC — https://www.sciencedirect.com/science/article/pii/S2213846324002359 — iter 1
- [Ye et al., CoRL 2021 / arXiv 2007.04561] Auxiliary Tasks Speed Up PointGoal Nav — https://arxiv.org/pdf/2007.04561 — iter 2 (fetch verified)
- [Desai & Lobel, WACV 2021] Auxiliary Tasks for Point-Goal Nav — https://openaccess.thecvf.com/content/WACV2021/papers/Desai_Auxiliary_Tasks_for_Efficient_Learning_of_Point-Goal_Navigation_WACV_2021_paper.pdf — iter 2
- [arXiv 2510.22940] Generating Auxiliary Tasks with RL (taxonomy) — https://arxiv.org/html/2510.22940v4 — iter 2
- [arXiv 2212.08860] Pre-Trained Image Encoder for Generalizable Visual RL — https://arxiv.org/pdf/2212.08860 — iter 2
- [arXiv 2510.23148] Adapting Interleaved Encoders with PPO — https://arxiv.org/html/2510.23148v1 — iter 2
- [arXiv 2106.05139] Pretrained Encoders are All You Need — https://arxiv.org/pdf/2106.05139 — iter 2
- [arXiv 2310.19670] Spatiotemporal Attention Enhances Lidar Nav — https://arxiv.org/html/2310.19670v2 — iter 2 (fetch verified)
- [PMC12540343] Spatiotemporal transformer obstacle avoidance — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12540343/ — iter 2
- [PMC11821260] Self-attention DRL crowd nav limited FOV — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11821260/ — iter 2
- [arXiv 2603.06729] Don't Freeze, Don't Crash (dense-crowd safe range) — https://arxiv.org/html/2603.06729 — iter 3
- [arXiv 2408.03029] Self-Adaptive Reward Shaping for RL — https://arxiv.org/html/2408.03029v1 — iter 3
- [US Patent 12236786] TTC threshold calibration — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12236786 — iter 3
- [US Patent 10300912] Collision-avoidance apparatus (multi-stage TTC) — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10300912 — iter 3
- [US Patent 11074481] Environment navigation using RL (geometry-prediction aux loss) — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11074481 — iter 3
- [arXiv 2011.03981] 3D Occupancy Prediction for nav in occluded env — https://arxiv.org/pdf/2011.03981 — iter 3
- [PMC12907402] Transformer motion-forecast + Safe-RL (CBF shield) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12907402/ — iter 3

## Dead ends
- ScienceDirect predictive-auxiliary-task paper (S2210970624000234): WebFetch HTTP 403 (paywall) — could not verify quantitative detail; retained as title/abstract evidence only.
- TTC-threshold concrete numbers: the only specific values (4s/6s) come from automotive ADAS patents (dynamic on-road, different speed/scale) — usable as multi-stage/soft-gate STRUCTURE, NOT as a transferable horizon value for a quadruped in a static forest.
- Occupancy-forecast + Safe-RL hits (PMC12907402) enforce safety with an inference-time CBF SHIELD — OUT OF SCOPE (eval pipeline immutable, no inference-time filter). Only the occupancy-feature-injection idea is in-scope.
- "Curriculum / domain-randomization over density" (recurrent in dense-nav hits) remains forbidden by sec 5 — not re-listed as a lever.

## For the brainstormer
- **Lever (a) is well-grounded and minimal:** replace B2's fixed d_safe distance gate with a TIME-TO-COLLISION trigger (`TTC = clearance/max(v_fwd,eps) < t_horizon`). Two independent lines (Tfresh TTC-force; LSTM anticipatory reward) confirm a TTC/predicted trigger brakes EARLIER than a distance gate precisely because it folds relative velocity in, auto-scaling onset clearance with speed — the exact fixed-horizon defect B2 isolated. This is the hypothesis-isolating test (holds RL recipe + braking primitive fixed, varies ONLY the horizon).
- **Price in the over-caution risk explicitly (the B2 falsification clause names rising timeout).** "Don't Freeze, Don't Crash" (2603.06729) shows the recipe: POTENTIAL-BASED shaping (preserves the optimal policy) + DENSITY-ADAPTIVE scaling holds freezing/timeout <1% while extending OOD margin. Prefer a SOFT/graded or MULTI-STAGE TTC ramp (warning vs actuation) over a hard gate (ADAS patents). Win criterion stays: lift up-weighted d>=0.08 (esp. d0.16) WITHOUT >2pp ID loss AND without timeout creep.
- **Lever (b) is well-grounded and higher-ceiling:** a self-attention LIDAR perception head as a feature extractor feeding the actor-critic is a documented route to better DENSE/cluttered GENERALIZATION (2310.19670: best-in-class sim-to-sim, +5.7pp from the attention ablation; "selective perception of collision-relevant sectors" = d08-B2's clutter-sensitive, angular-resolution-preserving head). Prediction-based aux heads on a shared belief module improve PPO nav generalization (Ye 2021).
- **Transfer caveat for lever (b):** moving a BC-pretrained attention encoder into PPO is typically STAGED, not naive joint training — freeze the policy/core and fine-tune the encoder, or use a frozen pretrained encoder + RL head, to preserve the representation and stabilize convergence (2510.23148, 2106.05139). The brainstormer should specify the transfer protocol, not just "add the head."
- **The a<->b bridge (lowest-architecture-risk anticipation):** a GEOMETRY/OCCUPANCY-PREDICTION AUXILIARY LOSS backpropagated into the policy (UNREAL-style, US11074481; cf. Ye 2021 prediction heads) builds the anticipatory, wider-horizon representation lever (b) wants using only an auxiliary head around the immutable core (sec 12.8 FREE) — no new paradigm, no eval-pipeline change. This is a candidate middle path if a full attention-head transfer is judged too many moving parts for one batch.
- **Reject (unchanged):** a stronger or earlier-but-still-distance-gated in-range brake (B2 proved structurally too late); any inference-time CBF/safety-filter (eval immutable); curriculum/domain-randomization over density (sec 5).
