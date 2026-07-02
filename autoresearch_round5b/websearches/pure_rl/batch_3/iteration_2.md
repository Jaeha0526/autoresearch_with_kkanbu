# Iteration 2 — Stream `pure_rl`, Batch 3

## Search rationale
Batch-3 lever (b) is folding d08-B2's CONFIRMED global-attention LIDAR perception head into the pure_rl PPO policy (a cross-paradigm transfer test). Two sub-questions the brainstormer must ground: (i) do auxiliary PREDICTION heads / learned perception heads improve PPO navigation GENERALIZATION (not just IID), and (ii) how is a pretrained IL attention encoder transferred into an RL/PPO policy (freeze vs fine-tune, stability), and (iii) does a self-attention LIDAR head specifically help OOD/dense generalization. These three terms target each.

## Search terms used
1. "auxiliary task reinforcement learning representation learning generalization PPO obstacle navigation prediction head"
2. "attention encoder pretrained imitation learning transfer to reinforcement learning policy fine-tune PPO"
3. "self-attention lidar perception head deep reinforcement learning out-of-distribution generalization obstacle density"

## Findings

### Term 1: auxiliary prediction heads + PPO navigation generalization
- [Ye et al., CoRL 2021 / arXiv 2007.04561] "Auxiliary Tasks Speed Up Learning PointGoal Navigation" — **directly load-bearing:** PREDICTION-BASED auxiliary heads on a SHARED BELIEF MODULE (separate heads, fused into the policy head) added to DD-PPO; improve BOTH sample efficiency AND generalization to unseen environments; acts as an implicit regularizer toward richer state abstractions. On-policy aux training works with PPO. (fetch verified.) URL: https://arxiv.org/pdf/2007.04561
- [Desai & Lobel, WACV 2021] "Auxiliary Tasks for Efficient Learning of Point-Goal Navigation" — corroborating: aux tasks improve point-goal nav efficiency. URL: https://openaccess.thecvf.com/content/WACV2021/papers/Desai_Auxiliary_Tasks_for_Efficient_Learning_of_Point-Goal_Navigation_WACV_2021_paper.pdf
- General taxonomy (from result): model-free RL aux tasks are reconstruction-, prediction-, or contrastive-based; "almost the benchmark for representation learning in RL." A prediction-based head (forecast future occupancy/observation) is the anticipation-relevant subtype. URL: https://arxiv.org/html/2510.22940v4

### Term 2: transferring a pretrained IL attention encoder into PPO
- [arXiv 2212.08860] "Pre-Trained Image Encoder for Generalizable Visual RL" — pretrained representations improve policy GENERALIZATION + learning speed in model-free RL/IL. URL: https://arxiv.org/pdf/2212.08860
- [arXiv 2510.23148] "Adapting Interleaved Encoders with PPO" — an interleaved perception transformer encoder integrated with a PPO policy shows MORE STABLE convergence + LOWER reward variance than standard PPO. Caveat surfaced: a documented pattern is to FREEZE policy weights and fine-tune only the (prompt/encoder) transformer via PPO — i.e. transfer is staged, not naive joint training. URL: https://arxiv.org/html/2510.23148v1
- [arXiv 2106.05139] "Pretrained Encoders are All You Need" — frozen pretrained encoder + RL head is a viable transfer recipe. URL: https://arxiv.org/pdf/2106.05139

### Term 3: self-attention LIDAR head -> dense/OOD generalization
- [arXiv 2310.19670] "Spatiotemporal Attention Enhances Lidar-Based Robot Navigation" — **strongest analogue to d08-B2's head:** attention over angular LIDAR SECTORS as a feature extractor feeding the actor-critic; attention's contribution is "selective perception: emphasizing collision-relevant sectors." Best GENERALIZATION among compared approaches in cluttered sim-to-sim transfer (79.2% vs 78.4% CNN baseline); +5.7pp from the attention ablation. (fetch verified.) URL: https://arxiv.org/html/2310.19670v2
- [PMC12540343] "End-to-end obstacle avoidance ... spatiotemporal transformer" — multi-head self-attention over LIDAR; "exceptional generalization and scalability" in densely cluttered randomly-distributed-obstacle environments. URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12540343/
- [PMC11821260] "Visual Target-Driven Crowd Nav with Limited FOV using Self-Attention DRL" — self-attention improves DRL nav under partial observation. URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11821260/

## Interpretation (1-3 sentences)
Lever (b) is well-supported: a self-attention LIDAR perception head used as a feature extractor feeding an actor-critic is a documented route to better DENSE/cluttered generalization (2310.19670: best-in-class sim-to-sim transfer, +5.7pp from attention), and prediction-based auxiliary heads on a shared belief module improve PPO navigation generalization (Ye 2021) — both consistent with d08-B2's clutter-sensitive, angular-resolution-preserving win. Important design caveat for the brainstormer: transferring a pretrained IL encoder into PPO is typically STAGED (freeze policy / fine-tune encoder, or frozen encoder + RL head) rather than naive joint training, to preserve the representation and stabilize convergence.
