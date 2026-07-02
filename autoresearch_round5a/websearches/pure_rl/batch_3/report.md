# Websearch Report — Stream `pure_rl`, Batch 3

**Stream**: pure_rl
**Batch**: 3
**Total iterations**: 2 (iter 1 = search; iter 2 = kkanbu ENOUGH, no searches)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (2 succeeded: arXiv 2512.09537, 2605.15782; 1 failed: arXiv 2409.09882 PDF returned corrupted/binary, retained at index fidelity, flagged, not fabricated)
**Cap hit**: no (loop closed by kkanbu ENOUGH at iteration 2, well under the 5-iteration cap)
**kkanbu unreachable events**: 0

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 terms, folding the 4 themes cleanly):
- "quadruped velocity command tracking deceleration braking distance system identification"
- "hierarchical legged navigation high-level velocity command low-level controller tracking limits actuation"
- "robot stopping distance approach speed navigation safety constraint braking envelope"

**Search resolution** (full detail in [iteration_1.md](iteration_1.md)):
- Term 1 → the transferable hit is a METHOD, not a single paper: sinusoidal-excitation of high-level velocity/yaw commands + least-squares regression to system-ID a black-box legged controller's command response (search-summary synthesis, no clean citation; treated as a design pattern). arXiv 2409.09882 (quadruped safety-index adaptation) surfaced but its PDF fetch failed. Automotive/rail braking patents confirm the target-vs-achieved-decel-with-latency control pattern. [cite: https://arxiv.org/pdf/2409.09882 ; https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6070682]
- Term 2 → GAP-confirmation + corroboration. REASAN (arXiv 2512.09537, DEEP FETCH) hard-bounds commanded velocity to loco limits (2.5/1.5/3) but does NOT model stopping distance/decel; TTC informs direction not magnitude. arXiv 2405.01792 explicitly states low-level policies mis-track / robots FALL under high or jumpy velocity commands — direct corroboration of B2's command-vs-realized gap + fall-under-hard-brake signature. arXiv 2011.12255 learns a robot-embedding to adapt to a black-box low-level controller. [cite: https://arxiv.org/html/2512.09537 ; https://arxiv.org/pdf/2405.01792 ; https://arxiv.org/pdf/2011.12255]
- Term 3 → the CONVERTER + a second GAP-confirmation. Korea Science/JEET decomposes STOPPING DISTANCE = free-running distance (sensor+processor latency) + braking distance (speed, friction, brake performance) — the textbook map from a measured decel to a required margin / enter-slow constraint. arXiv 2605.15782 (DEEP FETCH) uses a geometric ellipsoidal envelope that is position-based and explicitly NOT stoppability-aware. ABB's braking-distance SIMULATOR is the industrial controlled-stop-test analog (measures stop envelope to size safety zones). [cite: https://koreascience.or.kr/article/JAKO201635551194441.page ; https://arxiv.org/html/2605.15782v1 ; https://new.abb.com/news/detail/74174/prsrl-new-braking-distance-simulator-improves-safety-and-reduces-robotic-cell-footprint-by-up-to-25-per-cent]

### Turn 2 — kkanbu ENOUGH
**kkanbu decided**: enough field context (verbatim in [iteration_2.md](iteration_2.md)). The gap confirmations ARE the point — the field bounds command magnitude but nobody measures a frozen controller's realized braking envelope, so B3 is genuinely under-served. The two load-bearing transfers are already in hand: (a) sinusoidal-excitation system-ID to MEASURE the frozen loco's absorbable decel budget WITHOUT touching the checkpoint (respects the locomotion-read-only immutable); (b) the stopping-distance = free-running + braking-distance decomposition to convert that measured decel into a principled enter-slow / approach-speed threshold (not a hand-tuned scalar). Design directive: measure the budget via sinusoidal-excitation system-ID at fixed δ=0.04, derive the enter-slow threshold from the stopping-distance decomposition, sweep the single approach-speed scalar with the matched k=0.0 null, falsify on δ0.16 ≥+4pp WITHOUT δ0.12 giveback, no δ0.01-0.08 regression, giveback checked in FALLS not just collisions. (graph-confidence 0.657, llm_confidence 0.72; kkanbu flagged the technical method-endorsement as values-consistent extrapolation from low-confidence experiment-card observations, not a stored stance.)

## Citations summary
- [Zhao et al. 2024] "Safe Control of Quadruped in Varying Dynamics via Safety Index Adaptation" — https://arxiv.org/pdf/2409.09882 — used in: iteration_1 Term 1 (index fidelity only; PDF fetch corrupted)
- [Search-synthesis, no single citation] sinusoidal-excitation + least-squares system-ID of quadruped velocity-command tracking — used in: iteration_1 Term 1 (design pattern, flagged as non-citable)
- [US Patent 6070682] "Automatic deceleration control system / vehicle-to-obstacle distance control" — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6070682 — used in: iteration_1 Term 1 (off-domain, target-vs-achieved-decel pattern)
- [REASAN 2025] "Learning Reactive Safe Navigation for Legged Robots" — https://arxiv.org/html/2512.09537 — used in: iteration_1 Term 2 (DEEP FETCH; GAP-confirmation — command-limit not stopping-distance)
- [2024] "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots" — https://arxiv.org/pdf/2405.01792 — used in: iteration_1 Term 2 (corroborates command-vs-realized gap + fall-under-hard-command)
- [Kumar et al. 2020] "Learning Navigation Skills for Legged Robots with Learned Robot Embeddings" — https://arxiv.org/pdf/2011.12255 — used in: iteration_1 Term 2 (adapt nav policy to a black-box low-level controller)
- [Korea Science / JEET] "Path Planning for Autonomous Mobile Robot Based on Safe Space" — https://koreascience.or.kr/article/JAKO201635551194441.page — used in: iteration_1 Term 3 (LOAD-BEARING: stopping-distance = free-running + braking-distance decomposition)
- [2026] "Reactive Robot-Centric Safety for Autonomous Navigation in Constrained and Dynamic Environments" — https://arxiv.org/html/2605.15782v1 — used in: iteration_1 Term 3 (DEEP FETCH; GAP-confirmation — geometric envelope, not stoppability-aware)
- [ABB 2025] "New braking distance simulator improves safety..." — https://new.abb.com/news/detail/74174/prsrl-new-braking-distance-simulator-improves-safety-and-reduces-robotic-cell-footprint-by-up-to-25-per-cent — used in: iteration_1 Term 3 (industrial controlled-stop-test analog)

## Dead ends
- arXiv 2409.09882 PDF deep-fetch returned corrupted/binary content (3.3MB image-embedded PDF); the quadruped safety-index-adaptation finding is retained at WebSearch-index fidelity only, flagged, not fabricated.
- Term 1 was the weakest for on-domain LEGGED braking characterization: most hits were automotive/rail braking patents. The genuinely transferable piece (sinusoidal-excitation system-ID) came through as a search-engine synthesis without a single clean paper URL — recorded as a design pattern, not a citation.

## For the brainstormer
- **The measurement, not another reward term, IS the experiment.** The field robustly confirms (REASAN, arXiv 2605.15782) that nav-safety work bounds command MAGNITUDE / geometric position envelopes but does NOT measure or respect a frozen controller's realized BRAKING envelope. B3's controlled frozen-loco stopping test is genuinely under-served prior art — design it as the primary deliverable, converting B2's observational ~0.42 m/s² median into a MEASURED decel budget.
- **Characterization method (load-bearing transfer a):** measure the frozen loco's true absorbable sustained decel via SINUSOIDAL-EXCITATION SYSTEM-ID — command high-level body-velocity/yaw sweeps (incl. cruise→max-brake steps) off-policy, capture realized velocity, least-squares the response. This touches NO checkpoint, respecting the locomotion-read-only immutable. Run at a fixed benchmarking density (kkanbu said δ=0.04). Industrial analog: ABB's braking-distance simulator.
- **Converter (load-bearing transfer b):** feed the measured decel into the textbook STOPPING DISTANCE = free-running distance (sensor/processor latency) + braking distance (v²/2a at the measured a) decomposition to derive a PRINCIPLED enter-slow / approach-speed threshold — a margin, not a hand-tuned scalar. This is the nav-side lever a low measured budget justifies: reduce approach speed so the stopping distance fits the obstacle margin.
- **Discipline kkanbu is non-negotiable on:** (1) the matched 3-seed **k=0.0 NULL** for clean attribution (never run before); (2) sweep only the SINGLE approach-speed scalar (one-axis attribution); (3) two-sided fall-rate-aware falsifier — δ0.16 ≥+4pp WITHOUT δ0.12 giveback, no δ0.01-0.08 regression, giveback checked in FALLS not just collisions (the d10-B2 wound: capping to the MEASURED budget designs out the fall-tip-over failure).
- **Round-level framing:** the measured decel budget CALIBRATES the sibling approach-horizon fixes (d06-B3 decel-termination, d11-B4 inference speed cap, privileged_rl-B3 approach-speed prior) that currently assume ~1.64 m/s². B2's ~0.5-0.8 empirical says that is too permissive; a clean MEASURED number denoises the whole round. Surface this as the cross-stream value of the slot.
- **Corroboration to cite in the card's motivation:** arXiv 2405.01792 independently reports legged low-level policies mis-track / FALL under high or jumpy velocity commands — the exact command-vs-realized gap + fall signature B2 measured, i.e. the wall is a known (if under-studied) phenomenon, not a project artifact.
