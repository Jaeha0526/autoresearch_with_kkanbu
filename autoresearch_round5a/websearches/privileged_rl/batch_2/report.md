# Websearch Report — Stream `privileged_rl`, Batch 2

**Stream**: privileged_rl
**Batch**: 2
**Total iterations**: 2 (1 search round + kkanbu ENOUGH close)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 5 attempted / 2 successful (3 transport failures: preprints.org 403, mdpi.com 403, openreview PDF returned raw binary)
**Cap hit**: no (kkanbu closed with ENOUGH on turn 2; 5-iteration cap not reached)
**kkanbu unreachable events**: 0
**Active profile**: scientist (verified before first call); session ce8b0c55-c835-4ce3-b340-67a7ce2a71f9 reused across both calls; learn=False on every call.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (mechanism-question-driven, not benchmark-chasing):
- auxiliary clearance prediction head reinforcement learning navigation deployable student distillation
- speed maneuvering Pareto tradeoff reactive collision avoidance reward shaping time-to-collision
- density-conditional reward shaping curriculum-free obstacle density gating navigation

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: the cheapest deployable "teacher" for the clearance signal is an auxiliary self-prediction head on the actor's OWN 64-beam LIDAR (Terminal-Prediction template), not a separate-RL-task distillation (AuxDistill) or the asymmetric critic. [cite: arXiv:1907.10827, arXiv:2406.17168]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: speed and safety/clearance are a SMOOTH tunable Pareto (maritime PPO reward-weight sweep), NOT orthogonal; agile-nav TTC work corroborates the charge-through mode and shows NO explicit forward-speed brake decomposed from steering — the unactuated lever. [cite: MDPI JMSE 13:2233 / preprints 202510.2185, arXiv:2409.11962]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: geometric-state-gated conditional reward terms (perceived local clearance) are an established, curriculum-free design; staged reward curricula are OUT (immutable). [cite: ScienceDirect S0019057824005032, arXiv:2410.16790]

### Turn 2 — kkanbu ENOUGH
**kkanbu closed** (no new terms) → [see iteration_2.md](iteration_2.md). Recommended B2 direction: an EXPLICIT time-to-collision-gated forward-speed brake as a SEPARATE axis from steering (the lever neither B1 nor the TTC paper actuated), with the density-conditional gate folded in as its inference-time perceived-clutter trigger; falsifier must guard BOTH bands (delta0.16 lift AND no low-density over-braking regression). Clearance aux-head flagged as the better long-horizon route but secondary for a single-coefficient slot.

## Citations summary
- [Liu et al. 2024] "Reinforcement Learning via Auxiliary Task Distillation (AuxDistill)" — https://arxiv.org/abs/2406.17168 — used in: iteration_1 Term 1 (WebFetch deepened)
- [Pohlen/ Trott et al. 2019] "Terminal Prediction as an Auxiliary Task for Deep RL" — https://arxiv.org/pdf/1907.10827 — used in: iteration_1 Term 1
- [emergentmind] "Reinforcement Learning-Based Distillation Framework" (overview) — https://www.emergentmind.com/topics/reinforcement-learning-based-distillation-framework — used in: iteration_1 Term 1
- [MDPI JMSE 2025 13(12):2233] "Navigating the Trade-Offs: Quantitative Analysis of RL Reward Functions for Autonomous Maritime Collision Avoidance" — https://www.mdpi.com/2077-1312/13/12/2233 (also https://www.preprints.org/manuscript/202510.2185) — used in: iteration_1 Term 2 (deepen 403; finding from search summary)
- [Mark et al. 2024] "Reactive Collision Avoidance for Safe Agile Navigation" — https://arxiv.org/html/2409.11962v3 — used in: iteration_1 Term 2 (WebFetch deepened)
- [MDPI JMSE 2026 14(2):197] "Multi-USV Collision Avoidance, Priority-Driven + Expert-Guided DRL" — https://www.mdpi.com/2077-1312/14/2/197 — used in: iteration_1 Term 2 (context)
- [Jin et al. 2024] "Heuristic dense reward shaping for map-free navigation of industrial AMRs" — https://www.sciencedirect.com/science/article/pii/S0019057824005032 (https://www.researchgate.net/publication/385613665) — used in: iteration_1 Term 3
- [Dense-crowd nav] "Learning Mobile Robot Navigation in the Dense Crowd" — https://openreview.net/pdf?id=ifJdhHsZQqw — used in: iteration_1 Term 3 (deepen failed: PDF binary; context from search summary)
- [Sample-Efficient Curriculum RL for Complex Reward Functions 2024] — https://arxiv.org/html/2410.16790v1 — used in: iteration_1 Term 3 (boundary / dead-end marker)

## Dead ends
- arXiv:2410.16790 (two-stage reward CURRICULUM) → out of scope: collides with the no-curriculum immutable; kept only to mark that density-conditioning must be an inference-time geometric gate, not a staged schedule.
- WebFetch deepening was unreliable this run: preprints.org and mdpi.com returned 403, the OpenReview PDF returned raw binary. Findings for those three sources fall back to the WebSearch result summaries (noted inline in iteration_1.md).

## For the brainstormer
- **kkanbu's committed B2 direction = an EXPLICIT time-to-collision-gated forward-speed brake, decomposed as a SEPARATE axis from steering.** This is component (b) — the residual charge-through — which B1's critic enrichment did NOT touch. It is the single lever neither B1 nor the field's TTC work (arXiv:2409.11962) actually actuated, and arXiv:2409.11962 names the exact mechanism: a fast platform charges through dense gaps when actuation lag exceeds the control horizon.
- **Open-Q1 resolved toward TRADE-OFF, not orthogonal-add.** The maritime reward-weight sweep (MDPI 13:2233) shows speed and clearance/safety on a SMOOTH Pareto. Consequence: the falsifier MUST guard BOTH bands — a genuine delta0.16 lift AND no low-density (delta0.01-0.08) over-braking regression. A naive global slowdown that just trades low-density success for high-density success is the failure mode to design against.
- **Make the brake DENSITY-/CLUTTER-CONDITIONAL at inference (open-Q3), not a staged curriculum.** Gate the speed reduction on perceived local clearance / min-TTC from the 64 beams (geometric-state-gated reward terms, ScienceDirect S0019057824005032) so it brakes only where clutter warrants — this is how to avoid the low-density regression while keeping the no-curriculum immutable. kkanbu folds the density-gate IN as the inference-time form the brake takes, not a competing option.
- **Single-axis discipline:** if framed as a tuning-style slot, the surgical move is ONE TTC/clearance-gated forward-speed-brake coefficient on the REAL B1/B0 recipe (keep the asymmetric clearance-critic from B1 in place so (a) and (b) can be tested for ADDITIVITY vs trade-off). Do not bundle the aux-head and the brake in the same slot.
- **Secondary / next-batch lever (not this slot): a deployable clearance-prediction aux-head on the actor's own 64 beams** (Terminal-Prediction template, arXiv:1907.10827) — kkanbu's flagged better long-horizon route to capture component (a) WITHOUT the privileged critic, justified by B1's r=1.0 LIDAR-recoverability. Note as the natural B3 follow-on if B2 confirms the brake.
