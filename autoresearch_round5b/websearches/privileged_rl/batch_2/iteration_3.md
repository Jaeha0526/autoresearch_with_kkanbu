# Iteration 3 — Stream `privileged_rl`, Batch 2

## Search rationale
Iters 1-2 established the levers (time/survival penalty, mild entropy reduction,
warm-start) and the coupled collision<->time frontier. The remaining gap is a
THEORETICAL de-risking anchor: can we strengthen the progress incentive WITHOUT
re-opening the delta=0.16 collisions? That is exactly the policy-invariance
question for potential-based reward shaping. I also probe (a) the best-vs-final
CHECKPOINT selection lever (B1's cheapest, motivated by reward _|_ composite) and
(b) concrete legged/quadruped progress-reward + stuck-detection practice.

## Search terms used
1. "potential-based reward shaping policy invariance theorem navigation progress reward does not change optimal policy"
2. "checkpoint selection reinforcement learning training reward does not track evaluation success best checkpoint policy selection"
3. "legged quadruped navigation reward forward progress weight prevent stuck timeout commit through clutter"

## Findings

### Term 1: potential-based reward shaping (PBRS) invariance
- [Ng, Harada, Russell 1999] "Policy Invariance Under Reward Transformations" — THE theorem: F is potential-based iff F(s,a,s')=γΦ(s')−Φ(s); then every optimal policy of R+F is optimal for R (and vice versa). A progress reward built as a potential function provably does NOT change which policy is optimal -> does NOT shift the collision-vs-success optimum. URL: https://www.teach.cs.toronto.edu/~csc2542h/fall/material/csc2542f16_reward_shaping.pdf
- [2025] "Improving the Effectiveness of Potential-Based Reward Shaping in RL" — modern treatment; telescoping cancellation preserves return structure. URL: https://arxiv.org/pdf/2502.01307
- [2025] "Action-Dependent Optimality-Preserving Reward Shaping" — extends optimality-preserving shaping to action-dependent terms (a route to a progress term that bites without altering the optimum). URL: https://arxiv.org/pdf/2505.12611

### Term 2: checkpoint / policy selection (reward _|_ eval)
- Snippet (DQN/Atari 1312.5602 + Milvus): "average total reward is very noisy — small weight changes -> large state-distribution changes"; the final checkpoint "provides no guarantee of good performance"; policy selection is non-trivial. Directly corroborates B1's reward _|_ composite and the open "best-vs-final ckpt" question (seed_1 best-reward 251.7@422M vs evaluated final 243.6). URL: https://milvus.io/ai-quick-reference/how-do-you-evaluate-the-performance-of-a-reinforcement-learning-agent
- [2025] "Uncertainty-Guided Checkpoint Selection (UGCS)" — rank checkpoints by performance on HARD cases over a short window rather than final/peak-reward — a principled way to pick the checkpoint that maximizes hard-density (delta=0.12/0.16) success. URL: https://arxiv.org/html/2511.09864v1

### Term 3: legged/quadruped progress reward + stuck handling
- [2025] "SEA-Nav: Safe and Agile Quadruped Navigation in Cluttered Environments" — co-optimizes safety and agility (commit through clutter) in cluttered quad nav. URL: https://arxiv.org/pdf/2603.09460
- Snippet (Nature s41598-025-34956-7 + foothold-adaptation): reward "encourages forward progress, stability..."; STUCK DETECTION tracks recent base displacement (max displacement) to detect no-progress; clearance-aware motion rewards weight obstacle distance — a progress/anti-stuck term that is clearance-gated so it does not fire next to obstacles. URL: https://www.nature.com/articles/s41598-025-34956-7

## Interpretation
Decisive de-risking result: a goal_progress reward expressed as a POTENTIAL
(Ng 1999) provably leaves the optimal policy — hence the collision-vs-success
optimum — UNCHANGED, so strengthening progress shaping is the safest way to fight
mid-band timeouts without re-opening delta=0.16 collisions (the existing
`goal_progress=50` is already progress-like; a potential form is the safe lever).
Conversely a CONSTANT per-step/timeout penalty is NOT potential-based and WILL
shift the optimum toward shorter/committed episodes — that shift is desired but
must be MILD and clearance-gated so it does not buy collisions. Separately, the
best-vs-final CHECKPOINT lever is field-validated as a real, free source of gain
given reward _|_ composite (UGCS: select on hard-density success, not peak reward).

## ENOUGH
Stopping the loop. Reason: all three batch-2 open questions now have field
grounding — (1) time/survival/progress penalties remove hesitation, (2) the
collision<->time frontier + PBRS invariance tell us how to tune the operating
point WITHOUT re-opening collisions, (3) warm-start reduces seed variance but
imports source behavior (guard against B0's collisions) — sufficient for the
brainstormer to design B2.
