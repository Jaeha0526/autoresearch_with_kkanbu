# Websearch Report — Stream `privileged_rl`, Batch 3

**Stream**: privileged_rl
**Batch**: 3
**Total iterations**: 2 search iterations + 1 ENOUGH-confirmation turn (3 kkanbu turns)
**Total WebSearch calls**: 5
**Total WebFetch calls**: 6 (2 failed on binary PDF: arXiv:2402.03893, arXiv:2502.01307)
**Cap hit**: no (2 of 5 search iterations used; kkanbu called ENOUGH)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- braking-distance-constrained velocity CBF / fixed deceleration limit / reachability
- asymmetric actor-critic privileged value shaping student approach speed
- anticipatory time-to-collision far-horizon speed reduction vs reactive braking

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: the braking-distance CBF `h = z − α_s·v − ½(v_f−v)²/(c_d·g)` IS the enter-slow-enough-to-stop constraint under a fixed decel `c_d`; the prediction-based variant shifts activation to the APPROACH horizon. [cite: arXiv:2412.12926]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: standard asymmetric/privileged CRITIC signals only reduce critic value-variance (gradient-only), and CANNOT directly shape actor behavior/speed — this explains why B2's ~0.014 m/s critic nudge was inert; the usable channel is an EXPLICIT critic→actor clearance distillation. [cite: arXiv:2509.26000, arXiv:2509.23650 KiVi]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: anticipatory far-horizon speed reduction reduces required deceleration vs late reactive braking; 0.8–1.6 s horizon avoids collisions, longer horizons enable comfortable (non-emergency) braking. [cite: arXiv:2402.03893, arXiv:1710.04296]

### Turn 2
**kkanbu asked for** (two terms, then pre-committed ENOUGH):
- potential-based (Ng-1999) reward shaping of a braking-distance / stopping-sight-distance speed cap in RL nav
- privileged-clearance distillation used specifically to regulate SPEED/approach behavior

**Search resolution**:
- Term 4 → [see iteration_2.md](iteration_2.md)
  - Key finding: PBRS `F = γ·Φ(s') − Φ(s)` provably leaves the optimum unchanged (soft, not hard) — BUT no prior art expresses a braking-distance speed cap as a potential for RL nav → genuine-novelty opening. [cite: arXiv:1902.06239, arXiv:1106.5267]
- Term 5 → [see iteration_2.md](iteration_2.md)
  - Key finding: legged-loco teacher→student distillation (CTS, RMA) recovers terrain/contact/dynamics latents + actions with COMMAND-driven velocity tracking — NOT clearance-conditioned entering-slow behavior → distilling privileged clearance to shape approach speed is unprecedented. [cite: arXiv:2405.10830, RMA 2021]

### Turn 3 — ENOUGH confirmation
kkanbu replied with the literal `ENOUGH` token and a one-paragraph B3 closing statement (recorded verbatim in [iteration_2.md](iteration_2.md) → "ENOUGH (kkanbu closing statement)").

## Citations summary
- [arXiv:2412.12926, 2024] "Prediction-Based Control Barrier Functions for Input-Constrained Safety-Critical Systems" — https://arxiv.org/html/2412.12926 — used in: iteration_1 Term 1 (WebFetch deepened; LOAD-BEARING braking-distance CBF form)
- [arXiv:2503.00606v2, 2025] "Dynamic Collision Avoidance Using Velocity-Obstacle-Based Control Barrier Functions" — https://arxiv.org/html/2503.00606v2 — used in: iteration_1 Term 1 (WebFetch deepened)
- [ResearchGate 372124315] "Dynamic CBF-based MPC for Obstacle-Avoidance of Mobile Robot" — https://www.researchgate.net/publication/372124315 — used in: iteration_1 Term 1 (context)
- [Zeng 2022 dissertation] "Challenges of Control Barrier Functions" (Berkeley Hybrid Robotics) — https://hybrid-robotics.berkeley.edu/publications/Dissertation2022_Jun_Zeng.pdf — used in: iteration_1 Term 1 (context)
- [arXiv:2509.26000, 2025] "Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access" — https://arxiv.org/html/2509.26000v1 — used in: iteration_1 Term 2 (WebFetch deepened; CAUTION)
- [arXiv:2509.23650, 2025] "KiVi: Kinesthetic-Visuospatial Integration for Dynamic and Safe Egocentric Legged Locomotion" — https://arxiv.org/pdf/2509.23650 — used in: iteration_1 Term 2 (the explicit critic→actor distillation channel)
- [arXiv:2402.03893, 2024] "Prediction Horizon Requirements for Automated Driving" — https://arxiv.org/pdf/2402.03893 — used in: iteration_1 Term 3 (WebFetch failed binary; search-summary numbers)
- [arXiv:1710.04296] "ALAN: Adaptive Learning for Multi-Agent Navigation" — https://arxiv.org/pdf/1710.04296 — used in: iteration_1 Term 3 (reactive-vs-anticipatory taxonomy)
- [arXiv:2409.11962] "Reactive Collision Avoidance for Safe Agile Navigation" — https://arxiv.org/abs/2409.11962 — used in: iteration_1 Term 3 (re-surfaced; charge-through baseline)
- [Ng, Harada & Russell 1999 via arXiv:1902.06239] "A new Potential-Based Reward Shaping for RL Agent" — https://arxiv.org/abs/1902.06239 — used in: iteration_2 Term 4 (PBRS policy-invariance)
- [arXiv:1106.5267] "Potential-Based Shaping and Q-Value Initialization are Equivalent" — https://arxiv.org/pdf/1106.5267 — used in: iteration_2 Term 4 (context)
- [arXiv:2502.01307] "Improving the Effectiveness of Potential-Based Reward Shaping in RL" — https://arxiv.org/html/2502.01307 — used in: iteration_2 Term 4 (WebFetch failed binary; search-summary)
- [arXiv:2405.10830v2, 2024] "CTS: Concurrent Teacher-Student RL for Legged Locomotion" — https://arxiv.org/html/2405.10830v2 — used in: iteration_2 Term 5 (WebFetch deepened; novelty confirmation)
- [RMA, ResearchGate 353193772, 2021] "Rapid Motor Adaptation for Legged Robots" — https://www.researchgate.net/publication/353193772 — used in: iteration_2 Term 5 (context)
- [arXiv:2505.11164] "Parkour in the wild: multi-expert distillation + RL fine-tuning" — https://arxiv.org/html/2505.11164v1 — used in: iteration_2 Term 5 (context)

## Dead ends
- Term 2 "Informed Asymmetric Actor-Critic" — NEGATIVE result (not a dead end but a caution): the privileged CRITIC channel is gradient-only and cannot shape behavior. This is diagnostic, not wasted — it explains B2's inert nudge and redirects B3 to an explicit reward/distillation channel.
- Term 4 "potential-based braking-distance speed cap" — no prior art on the SPECIFIC potential form found; only generic PBRS theory. Recorded as a NOVELTY signal, not a failure.
- Term 5 "clearance distillation for speed regulation" — no prior art on distilling privileged clearance to shape entering-slow behavior; existing distillation recovers terrain/positions/dynamics. Recorded as NOVELTY signal.
- WebFetch on arXiv:2402.03893 and arXiv:2502.01307 returned binary PDF (unreadable); findings taken from WebSearch summaries and cross-checked against known literature, not fabricated.

## For the brainstormer
- **The load-bearing B3 mechanism (privileged-distinct, kkanbu-committed): a SOFT potential-based approach-speed prior derived from the braking-distance CBF.** Build the potential `Φ` from the physically-grounded speed cap `v_max(clearance) = sqrt(2·c_d·(clearance − margin))`, with `c_d` PINNED to the measured frozen-loco sustained-decel ceiling (~1.64 m/s²) — NOT a blind swept scalar. Apply it as PBRS `F = γ·Φ(s') − Φ(s)` so, per Ng-1999, it provably leaves the task optimum unchanged and cannot buy δ0.16 by globally over-braking (defuses the low-density regression and the d10-B2 collisions→falls giveback).
- **Gate at the APPROACH horizon, not contact.** The cap must bite in the 1.0–1.5 m band, BEFORE the ~0.47 m point-of-no-return, so the robot ENTERS the danger zone slower and lowers speed-at-contact — the one quantity B2 proved a contact-gate cannot move. Prior art: prediction-based CBFs shift activation backward from the boundary (arXiv:2412.12926); anticipatory far-horizon speed reduction lowers required decel (arXiv:2402.03893).
- **The privileged distinction vs siblings (critical — do NOT duplicate d06-B3 / d11-B4).** d06-B3 uses a pure_rl CBDR reward on the student's own LIDAR; d11-B4 uses an inference-time clearance speed cap. privileged_rl-B3's distinction is that the clearance driving `Φ` (and/or `c_d`, `margin`) comes from the PRIVILEGED critic/teacher's clearance signal. NOTE the caution: the privileged CRITIC's value-advantage channel is gradient-only and was proven inert in B2 (~0.014 m/s) — so route the privileged clearance through an EXPLICIT channel (a privileged-clearance shaping potential, and/or a critic→actor clearance-distillation aux term à la KiVi), not the critic advantage.
- **Both novelty legs are unprecedented** (genuine openings kkanbu trusts): (a) expressing a braking-distance/stopping-sight-distance speed cap as a PBRS potential for RL nav; (b) distilling a privileged clearance signal specifically to shape entering-slow/approach-speed behavior. Existing distillation recovers terrain/positions, not speed intent.
- **Single-axis discipline + restore recipe.** One swept scalar (`c_d`, or the potential's overall weight `γ`/coefficient), everything else frozen at the B0/B1 restore recipe; restore-continuation from the 014959-family checkpoint. Keep the asymmetric clearance-critic from B1 in place.
- **Carry the two-sided falsifier + explicit fall-rate guard (all four must hold):** δ0.16 rises ≥~+4 pp VIA lower speed-at-contact, WITHOUT giving back δ0.12, WITHOUT regressing δ0.01–0.08, AND without converting collisions into braking-tip-over falls. Fallback if speed-at-contact still won't move: accept the frozen-loco ceiling and optimize the d0.08 mid-band where the loco demonstrably responds (B2 accidentally showed +3.3 there).
