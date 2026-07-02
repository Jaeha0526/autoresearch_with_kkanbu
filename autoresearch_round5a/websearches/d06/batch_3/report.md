# Websearch Report — Stream `d06`, Batch 3

**Stream**: d06 (hybrid — cross-paradigm combination / improvement)
**Batch**: 3
**Total iterations**: 2 (turn 1 = 3 searches; turn 2 = ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 6 (2 succeeded: PMC9177691 + CaT html; 4 failed: 2 raw-PDF streams, 2 HTTP 403)
**Cap hit**: no (kkanbu returned ENOUGH at turn 2, under the 5-iteration cap)
**kkanbu unreachable events**: 0 (profile `scientist` verified active before first call; learn=False every call; one session reused)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (confirm the FORM — CBDR/bearing-rate gating + feasibility-window — not pin a number):
- "constant bearing decreasing range collision avoidance robot"
- "anticipatory time-to-collision reward shaping reinforcement learning navigation"
- "actuation-limited braking deceleration constraint legged robot"

kkanbu's rigor note: the bearing-rate gate must be measurable from LiDAR-only beams across frames,
and the term must shape on bearing-CONSTANCY (true collision course), not mere presence-in-cone —
the exact targeting failure B2 exposed (96% ambient gate firing).

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: CBDR is a real collision-course detector; the Drosophila LPLC1 circuit instantiates it
    and fires on bearing-CONSTANCY (via a back-to-front directional-motion proxy for bearing-rate),
    frontolaterally biased, triggering anticipatory SLOWING. [cite: https://pmc.ncbi.nlm.nih.gov/articles/PMC9177691/ ; https://en.wikipedia.org/wiki/Constant_bearing,_decreasing_range]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: RL-nav literature already prefers closing-rate/TTC surrogates over instantaneous range
    because TTC folds in velocity; the feasibility-window argument is field-stated almost verbatim
    ("distance/TTC depend on instantaneous geometry and often miss unfolding interactions"; "expected
    collision time performs better than distance-to-obstacle"). [cite: https://dl.acm.org/doi/abs/10.5555/3545946.3598797 ; https://arxiv.org/pdf/2508.07941 ; https://www.sciencedirect.com/science/article/pii/S092188902500106X]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: CaT (Constraints as Terminations) gives a PPO-compatible, minimal-change mechanism to
    enforce a deceleration BUDGET via stochastic terminations (no extra critic) — directly applicable to
    capping the rescue brake at the loco's ~1.64 m/s^2 so it can't tip into a fall. [cite: https://arxiv.org/html/2403.18765v1 ; https://arxiv.org/pdf/2312.17507]

### Turn 2 — ENOUGH
**kkanbu's verdict** (verbatim in [iteration_2.md](iteration_2.md)): the three terms converge cleanly on
the B2 failure; more searching is the over-coverage trap. Load-bearing result = LPLC1 (validates gating on
bearing-CONSTANCY, the conflict signal itself, not presence-in-cone). The feasibility-window argument is now
field-stated, not a hunch. CaT answers the decel-cap / giveback-hides-in-falls lesson with a PPO-minimal
termination mechanism. Carry-forward (verbatim): (1) gate on the conflict signal itself — inverse-TTC /
rate-of-range-closure, frontolaterally biased — not raw closing-speed-at-short-range; (2) enforce the decel
cap via a CaT-style termination on remaining decel capacity rather than another soft reward term; (3) hold
gate FORM fixed and pilot the single selectivity scalar (no transferable constant); (4) keep the two-sided
falsifier with the explicit fall-rate guard. Caution: treat the biological CBDR analogy as a form-validator
only (it says what to shape on, not the coefficient).

## Citations summary
- [Wikipedia] "Constant bearing, decreasing range" — https://en.wikipedia.org/wiki/Constant_bearing,_decreasing_range — iteration_1 Term 1
- [PMC 2022] "Neural mechanisms to exploit positional geometry for collision avoidance" (Drosophila LPLC1) — https://pmc.ncbi.nlm.nih.gov/articles/PMC9177691/ — iteration_1 Term 1 (WebFetch SUCCESS)
- [IEEE 2008] "A Robot Collision Avoidance Scheme Based on the Moving Obstacle Motion Prediction" — https://ieeexplore.ieee.org/document/4609703/ — iteration_1 Term 1
- [AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach" (Tfresh) — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iteration_1 Term 2 (WebFetch HTTP 403; snippet only)
- [arXiv 2508.07941, 2025] "Deep RL with anticipatory reward in LSTM for Collision Avoidance of Mobile Robots" — https://arxiv.org/pdf/2508.07941 — iteration_1 Term 2 (WebFetch failed: raw PDF; snippet only)
- [arXiv 2025] "RUMOR: RL for Understanding a Model of the Real World for Navigation in Dynamic Environments" — https://www.sciencedirect.com/science/article/pii/S092188902500106X ; https://arxiv.org/pdf/2404.16672 — iteration_1 Term 2 (field-framing source)
- [2024] "CaT: Constraints as Terminations for Legged Locomotion RL" — https://arxiv.org/html/2403.18765v1 — iteration_1 Term 3 (WebFetch SUCCESS)
- [arXiv 2312.17507, 2023] "Actuator-Constrained RL for High-Speed Quadrupedal Locomotion" — https://arxiv.org/pdf/2312.17507 — iteration_1 Term 3 (WebFetch failed: raw PDF; snippet only)
- [MDPI Electronics 14(22):4446] "Predictive Risk-Aware RL for Autonomous Vehicles Using Safety Potential" — https://www.mdpi.com/2079-9292/14/22/4446 — attempted deep-fetch Term 2 follow-up (HTTP 403; not used as evidence)

## Dead ends
- ACM Tfresh abstract + MDPI safety-potential paper: HTTP 403 (could not deep-read; rest on WebSearch snippets only).
- arXiv 2508.07941 and 2312.17507: WebFetch returned raw PDF byte-streams (not parseable); both rest on WebSearch snippets only. No fabricated content — flagged at every use.
- No search term returned zero usable results.

## For the brainstormer
- **Targeting signal is validated as bearing-CONSTANCY, not presence-in-cone.** Gate the d06-B3 term on the
  conflict signal itself — inverse-TTC / rate-of-range-closure (constant bearing + decreasing range),
  frontolaterally biased — computed from LiDAR beams across consecutive frames. This is the direct fix for
  B2's 96%-ambient untargeted gate. Biological precedent: Drosophila LPLC1 (PMC9177691). Treat it as a
  FORM-validator only — it says what to shape on, not the coefficient.
- **Construct the signal from LiDAR across frames**: the per-beam (or nearest-beam) range delta over time
  gives closing-rate; near-constant bearing of the nearest approaching obstacle in the ~4-6m approach band =
  collision course. Acting in this feasible band (outside the cruise braking distance) is the upstream
  intervention B2's mechanism analysis says is recoverable.
- **Feasibility-window argument is field-stated**: closing-rate / expected-collision-time beats
  instantaneous distance because it encodes velocity (Tfresh, RUMOR, LSTM-anticipatory). This is exactly why
  B2's late range gate under-reacted to positive-vx-at-point-blank.
- **Enforce the ~1.64 m/s^2 decel cap as a CaT-style stochastic termination on remaining decel capacity**,
  NOT as another soft reward term — minimal-change to the PPO pipeline, no extra critic, and it structurally
  prevents the rescue brake from tipping into a fall (answers the "giveback hiding in falls" lesson). This is
  the strongest, most actionable new piece this batch found (CaT, arXiv 2403.18765, deep-read confirmed).
- **Hold gate FORM fixed; pilot ONE selectivity scalar** — no transferable literature constant exists, so it
  stays a small sweep for clean single-axis attribution; B0/B1 restore recipe frozen.
- **Keep the two-sided falsifier with the explicit fall-rate guard**: δ0.16 ≥ +3pp WITHOUT a δ0.12 giveback,
  WITHOUT mid-band regression, and WITHOUT the giveback hiding in falls.
