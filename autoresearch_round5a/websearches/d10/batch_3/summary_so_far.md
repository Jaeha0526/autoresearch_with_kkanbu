# Summary So Far — Stream `d10` (tuning within constraint), Batch 3

## Current state relevant to this stream

`d10` is a **tuning** stream (§5 negation: no new losses/paradigms/architectures;
network core immutable; any other hyperparameter fair). Per §12.7, batch-1 tuned an
assigned baseline; **later batches re-target the current cross-stream champion**
(highest-composite complete card at brainstorm time, read from `index.md`).

**Re-target for B3 (per orchestrator + §12.7)**: the champion **d07-B1 armA = 87.28 ± 0.56**
(`experiment_cards/d07/batch_1/B1.json`) — a *privileged-teacher → LIDAR-student DAgger
distillation* (queries at fixed δ=0.04). Note `index.md` currently logs a **TIE**: d11-B2
= **87.96 ± 0.83** (a DAgger-beta sweep on that same d07-B1 armA lineage). Any B3 claim
within the champion CI is within seed noise, not an improvement.

**d10's own lineage and dominant failure mechanism** (from `experiment_cards/d10/batch_{1,2}`):
the binding ceiling is the **δ=0.16 collision tail**, collision-dominated with **zero
timeouts** at every density. d10-B1 (entropy 30× raise, composite 84.80 ± 1.22) was
FALSIFIED as a *coverage-window-slide*: +11pp at δ0.12 bought by −3pp at δ0.16; the
reaction law is not density-invariant (close-range braking-gain collapses 0.12→0.16).
The δ0.16 failures are **charging-through single low-clutter obstacles at +68% closing
speed**, not being physically cornered — a reactive-braking *commitment* problem.

**d10-B2 (the directly relevant prior result)** tested a BLUNT closing-speed-commitment
penalty `-k·closing_speed·1[range<d_gate=1.0m]`, single-scalar k sweep on the pure_rl-B0
PPO restore recipe. **FALSIFIED** (k=0.5 peak, composite 84.30 ± 0.42 ≈ d10-B1, below
champion). Mechanism (B2 part 6/7): the penalty is **real but untargeted** — as k rises
at δ0.16, collisions fall MONOTONICALLY (40→23→15→13%) but **falls rise MONOTONICALLY**
(1→9→16→19%); success stays flat ~68. It **converts collisions → FALLS, not successes**,
because hard deceleration exceeds the **frozen low-level loco controller's absorbable-decel
budget** (braking-induced tip-over, frozen-away-from-contact). Failure-set overlap is low
(core/union 0.12), so ~68–70 is a **RESCUE/RUIN balance point**, NOT a fixed coverage wall.

## Relevant prior websearch report (batch_2)

`websearches/d10/batch_2/report.md` resolved the TTC reward-shaping literature: TTC =
range / closing-speed folds distance+velocity into one scalar (JMSE-2025); Tfresh (AAMAS
2023) shows TTC/expected-collision-time beats raw distance as a risk signal; an action-
dependent closing-speed penalty is NOT Ng-1999 policy-invariant (ADOPS 2025) — genuine-lift
verdict must rest on the per-density falsifier. **Open from batch_2**: no quadruped-specific
TTC-reward coefficient; coefficient magnitude must be PILOTED. WebFetch was blocked in
batch_2 (summary-only findings).

## Known open questions (B2 part 7 = the actionable prescription)

The next experiment must move from a BLUNT magnitude penalty to a **SELECTIVE, decel-bounded**
one. Specifically (B2 part 7):
1. **GATE on the conflict signal itself** — rate-of-range-closure / **inverse-TTC** — NOT
   raw closing-speed magnitude, so the penalty fires only on the ~18 true-conflict approaches
   and not on winnable layouts it currently ruins.
2. **CAP commanded deceleration to the loco-controller's absorbable budget** so a rescue
   cannot tip into a fall.
3. **Two-sided falsifier + explicit fall-rate guard**: δ0.16 must rise ≥+4pp WITHOUT δ0.12
   giveback AND WITHOUT low-band (δ0.01–0.08) regression AND without buying it in falls.

What we DON'T yet know: (a) the canonical form/threshold for an **inverse-TTC / TTC-gated**
brake trigger in legged RL; (b) how to **measure or bound the absorbable-decel budget** of a
frozen hierarchical loco controller (jerk/decel limits, fall-avoidance reflexes); (c) whether
a TTC-gated decel-capped reward can be expressed as a single-scalar tune (d10 is a tuning
stream) rather than a new loss; (d) the strategic tension: §12.7 says re-target the champion
(a DAgger/BC distillation), but the TTC-decel lever is a PPO reward-shaping lever — does it
even apply to the distillation champion, or does B3 grind a different champion hyperparameter?
