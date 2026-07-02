# Iteration 2 — Stream `privileged_rl`, Batch 2

## Search rationale
Iter-1 settled the "time/survival penalty removes hesitation" lever. This turn
covers the other two open questions from `summary_so_far.md`: (3) warm-start vs
from-scratch as a SEED-VARIANCE reducer for PPO (B1's mid-band tax is the seed-
variable part), and (2) the operating-point / reward-weight tuning frontier the
403'd maritime paper teased. Third term targets the entropy_cost lever, since
B1's hesitancy = high stop-fraction/dithering and entropy is a permitted knob.

## Search terms used
1. "warm start fine-tuning PPO from pretrained policy reduce seed variance reproducibility deep reinforcement learning"
2. "entropy coefficient PPO policy indecision dithering commitment stop-and-go behavior navigation tuning"
3. "tuning reward weights Pareto frontier collision penalty step penalty navigation success rate operating point"

## Findings

### Term 1: warm-start / seed-variance
- [Henderson/Islam 2017] "Reproducibility of Benchmarked Deep RL Tasks for Continuous Control" — same hyperparameters + different seeds can yield training curves "that do not fall within the same distribution at all"; canonical evidence that seed variance is large and that averaging/warm-starting matters. URL: https://arxiv.org/pdf/1708.04133
- [2024] "Efficient Online RL Fine-Tuning Need Not Retain Offline Data" — warm-start fine-tuning from a pretrained policy; initializing with pretrained-policy ACTIONS works significantly better than random for online fine-tuning (warmup-phase length matters; risk of early overfitting). URL: https://arxiv.org/pdf/2412.07762
- Snippet synthesis: copying parameters from a trained policy initializes PPO "with nearly as good performance as the well-trained policy" -> warm-start anchors the policy near the source's operating regime (for us, B0's commit regime) and should tighten seed spread — BUT it also imports the source's behavior, i.e. the known risk of re-importing B0's delta=0.16 collisions.

### Term 2: entropy / dithering / commitment
- [2025] "When Maximum Entropy Misleads Policy Optimization" — high entropy regularization can MISLEAD optimization; too much entropy sustains stochastic/dithering actions. Supports LOWERING entropy_cost (from B0/B1's 0.0112) to reduce mid-band dithering/stop-and-go. URL: https://arxiv.org/pdf/2506.05615
- [2024] "Entropy adjustment by interpolation for exploration in PPO" — adaptive/scheduled entropy coefficient (a permitted optimization schedule, not curriculum) to tune exploration vs commitment. URL: https://www.sciencedirect.com/science/article/abs/pii/S0952197624005591
- Snippet caution: higher entropy coeff lets the agent train longer / avoids catastrophic learning — so any entropy REDUCTION must be mild to preserve the delta=0.16 collision-aversion's exploration.

### Term 3: reward-weight Pareto / operating point
- [2025] "A Quantitative Analysis of RL Reward Functions ..." (preprints mirror of MDPI maritime) — varying reward weights under PPO maps the collision-safety vs mission-time FRONTIER; a negative collision reward makes the policy MORE CONSERVATIVE / lowers success — the exact collision<->timeout coupling. (Both MDPI + preprints full-text 403'd; finding from snippets/abstract.) URL: https://www.preprints.org/manuscript/202510.2185/v1/download
- [2019] "Anti-Jerk On-Ramp Merging Using DRL" — explicit Pareto front across penalty-weight configs (collision vs jerk) showing different operating points are SELECTED by adjusting penalty weights. URL: https://arxiv.org/pdf/1909.12967
- [2403.01450] "Collision-Free Robot Navigation ... learning-based convex MPC" + LiDAR-distance-shaped exponential collision penalty (decays with clearance) — a clearance-graded penalty that bites only near obstacles, leaving free-space speed unpenalized. URL: https://arxiv.org/pdf/2403.01450

## Deepened (WebFetch)
- Preprints maritime mirror (202510.2185/v1/download): HTTP 403 Forbidden — could not retrieve full text; relying on the consistent search-snippet finding (collision penalty up => conservative/lower-success; weight sweep maps the frontier).

## Interpretation
Two of B1's three batch-2 levers gain field support here. (a) WARM-START from B0
is a recognized seed-variance reducer that anchors the policy near the source's
commit regime — but it imports the source's behavior, confirming B1's explicit
guard that warm-start must be checked NOT to re-import B0's delta=0.16 collisions.
(b) A MILD entropy_cost reduction is a low-risk, permitted lever directly targeting
dithering/stop-and-go, with the caveat that over-reduction harms the exploration
that produced the collision-aversion. The operating-point literature reinforces
that collision and time penalties sit on a coupled frontier — so the mid-band-
timeout fix must be MILD and verified against the delta=0.16 collision metric.
