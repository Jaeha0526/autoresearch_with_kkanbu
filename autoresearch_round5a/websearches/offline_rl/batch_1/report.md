# Websearch Report — Stream `offline_rl`, Batch 1

**Stream**: offline_rl
**Batch**: 1
**Total iterations**: 2
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 attempted, 0 succeeded (WebFetch hard-redirects to context-mode in this env; ctx_* tools could not be loaded — ToolSearch disabled). Findings are at WebSearch-summary depth only.
**Cap hit**: no (kkanbu signaled ENOUGH at turn 2; the 5-iteration cap was not reached)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- failure-aware reweighting offline RL suboptimal data CQL IQL
- conservative offline RL out-of-distribution generalization CQL vs IQL tail performance
- Cal-QL RLPD offline-to-online fixed distribution navigation sample efficiency

(kkanbu deliberately left the architecture-port question un-searched: it holds architecture
fixed as a constraint, concentrating the lever on training objective and data.)

**Search resolution**:
- Term 1 -> [see iteration_1.md](iteration_1.md)
  - Key finding: on mixed (mostly-low-return) datasets CQL/IQL/TD3+BC under-exploit the few
    high-return trajectories; algorithm-agnostic dataset-sampling reweighting recovers the lost
    improvement. [cite: https://github.com/Improbable-AI/harness-offline-rl]
- Term 2 -> [see iteration_1.md](iteration_1.md)
  - Key finding: strict CQL conservatism restricts OOD generalization beyond support; MILDER
    pessimism (MCQ) generalizes better — MCQ 72.8 vs IQL 59.9 on non-expert data.
    [cite: https://openreview.net/pdf?id=VYYf6S67pQc]
- Term 3 -> [see iteration_1.md](iteration_1.md)
  - Key finding: Cal-QL calibrates CQL Q-values for efficient offline->online finetuning (42%
    lower regret than IQL, strong on maze nav) but REQUIRES an online phase — out of scope for a
    fixed-distribution offline loop. [cite: https://arxiv.org/html/2303.05479v4]

### Turn 2
**kkanbu replied ENOUGH** (verbatim in [iteration_2.md](iteration_2.md)). It picks milder
conservatism targeting the OOD-density tail as the PRIMARY lever, return reweighting as a
SECONDARY diagnostic probe, and sets Cal-QL aside (online phase breaks the fixed-distribution
control). No further searches requested.

## Citations summary
- [Yue et al.] "Harnessing Mixed Offline RL Datasets via Trajectory Weighting" — https://github.com/Improbable-AI/harness-offline-rl — used in: iteration_1.md Term 1
- [—] CQL-ReDS (Reweighted Distribution Support) — https://www.emergentmind.com/topics/conservative-q-learning-cql-model — used in: iteration_1.md Term 1
- [Lyu et al. 2022] "Mildly Conservative Q-Learning (MCQ)" (NeurIPS) — https://openreview.net/pdf?id=VYYf6S67pQc — used in: iteration_1.md Term 2
- [—] "DiSA-IQL: Offline RL for Robust Soft Robot Control under Distribution Shifts" — https://arxiv.org/pdf/2510.00358 — used in: iteration_1.md Term 2
- [Kumar et al. 2020] "Conservative Q-Learning for Offline RL" (CQL) — https://arxiv.org/pdf/2006.04779 — background, iteration_1.md Term 2
- [Kostrikov et al. 2022] "Offline RL with Implicit Q-Learning" (IQL) — https://openreview.net/forum?id=68n2s9ZJWF8 — background, iteration_1.md Term 2
- [Nakamoto et al. 2023] "Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning" (NeurIPS) — https://arxiv.org/html/2303.05479v4 — used in: iteration_1.md Term 3

## Dead ends
- None of the three terms was a search dead end; all returned usable, on-topic literature.
- Cal-QL (Term 3): usable literature but kkanbu rated it OUT OF SCOPE for batch-1 (needs an online
  finetuning phase) — a scoping exclusion, not a dead end.
- WebFetch deep-dives could not run (environment redirect + unavailable ctx tools), so findings are
  WebSearch-summary depth only; no deeper paper detail was fabricated.

## For the brainstormer
- PRIMARY lever (kkanbu's pick): MILDER CONSERVATISM for the OOD-density tail. MCQ-style mild
  pessimism, or CQL with a tuned/reduced `cql_alpha`, directly targets the 0.12/0.16 collapse —
  the single-density-train -> OOD-density-eval setup makes "generalization beyond support" the
  literal failure mode. CQL is already wired (`cql_alpha=1.0` default); architecture-neutral and
  satisfies the (512,256,128) core + 3D-velocity constraints. MCQ would need a trainer modification
  (extra scope, SLURM-ALGO cap applies).
- SECONDARY / diagnostic lever: return-or-trajectory REWEIGHTING of the f21 mixed dataset (Yue et
  al.). Algorithm-agnostic, drop-in for the existing IQL/CQL trainer, no architecture change.
  kkanbu wants it run AS A DIAGNOSTIC — instrument whether it moves the OOD tail (0.12/0.16) vs
  merely the in-distribution mean (0.01-0.04); a tail-only gain is the meaningful one.
- MANDATORY regardless of lever: port the policy onto the (512,256,128) core; treat the
  LIDAR-attention block as an auxiliary module around it. Expect to re-validate against the anchor
  under the new core (the port itself may shift composite).
- SET ASIDE for batch-1: Cal-QL / offline->online — the online finetuning phase is out of scope for
  the fixed-distribution offline loop and breaks the clean single-density control.
- BEAT-BAR: composite must clear CI upper 65.94 (not just the 62.98 point estimate) to count as a
  real improvement; weight is on 0.12/0.16, so report the per-density tail, not just composite.
- CAVEAT to pass to the builder: deeper paper-level detail (exact MCQ objective form, reweighting
  hyperparameters) was not retrievable (WebFetch unavailable); pull the MCQ / trajectory-weighting
  papers directly at implementation time.
