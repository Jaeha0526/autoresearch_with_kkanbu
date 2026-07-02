# Summary So Far — Brainstormer, Stream `d10`, Batch 2

## 1. This stream-batch's websearch findings
(Source: `autoresearch_round5a/websearches/d10/batch_2/report.md`, 3 iterations, 6 WebSearch calls, kkanbu returned ENOUGH on turn 3.)

- **Committed territory**: a single-knob A/B that attacks closing-speed COMMITMENT directly on the pure_rl (PPO) restore recipe — add ONE reward term = a soft **inverse-TTC penalty** (penalty proportional to closing-speed, gated on short LiDAR range; TTC = closest-beam-range / closing-speed), swept as ONE scalar coefficient, everything else fixed at the B1/B0 recipe. Do NOT re-tune entropy (B1's falsified window-slide lever).
- **Form**: TTC = range / closing-speed is the canonical single-scalar risk signal folding both distance and closing velocity (JMSE-2025, Tfresh AAMAS-2023). Tfresh evidence: TTC / expected-collision-time beats raw distance as the risk signal — favors a velocity-aware gate over a pure proximity penalty. Concrete form to prefer: penalty proportional to `closing_speed * 1[range<d_gate]` (or proportional to `closing_speed/range` near contact). (iter 1 terms 1+3, iter 2 term 1.)
- **Invariance caveat (load-bearing)**: a closing-speed penalty is ACTION-dependent (velocity is the action) so it is NOT Ng-1999 policy-invariant by default (ADOPS 2025, arxiv 2505.12611). Allowed (§5 permits objective changes) but the "genuine fix" verdict rests ENTIRELY on the per-density falsifier, not any borrowed invariance proof. (iter 2 term 3.)
- **Coefficient magnitude has NO literature constant** (WebFetch blocked; no quadruped-specific TTC-reward scalar found; Omni-Perception PD-RiskNet is structurally adjacent but risk-field, not a single scalar). Treat the coefficient as a quantity to PILOT (small range-sweep), not a constant to pin blindly. **Mirror-image trap**: too-strong braking could buy delta0.16 by globally over-braking and regressing delta0.01-0.08 (JMSE-2025 speed-vs-safety Pareto) — eyeball low-density bands don't regress. (Dead-ends + "For the brainstormer" sections.)

## 2. Project conventions for this stream
Verbatim from program.md §5 ("Tuning (streams 10-11) defined by negation") and §12.7 (d10-d11):

- §5: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- §5: "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned upfront; later batches re-target the current champion (§4.5, §12.7)."
- §12.7: "Later batches re-target the current champion = the highest-composite `complete` card across all streams at brainstorm time (read from the maintainer's `index.md`). Tuning still touches only hyperparameters, so any champion — including a d08/d09 exotic — is a legal target (grind its hyperparameters, not its architecture)."
- §12.7: "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."
- §5 reward note: "Reward structure (RL only) — shaping terms, collision weighting, curricula. `velocity_smoothness_scale` is a kkanbu-available knob." (A reward-shaping term is an allowed training-objective change for an RL paradigm.)

## 3. Within-stream prior cards (R5)
(`experiment_cards/d10/batch_1/B1.json`, status `complete`, reopen_candidate=false. No `state/anchors/d10.json` — d10 is a tuning stream with no own anchor; its bar is the targeted champion card.)

- **d10-B1** — *single-axis optimization-schedule tune, PPO entropy_cost 0.000172->0.005 (constant), restore-continuation from the same 014959 checkpoint pure_rl-B0 used.* Status: **complete, FALSIFIED**.
  - Result: 3-seed composite **84.80 +/- 1.22**. Above pure_rl paradigm anchor (83.0, CI-separated) but below the tuned bar (87.5).
  - Per-density vs pure_rl-B0 anchor (100/100/96/87/69/73): delta = 0.01:+0.0, 0.02:-1.7, 0.04:+1.3, 0.08:+1.3, 0.12:**+11.0**, 0.16:**-3.0**. delta0.12 rose robustly; delta0.16 flat-to-down (CI [69,72] below 73 anchor).
  - Falsification clause (BOTH delta0.12 AND delta0.16 must rise >=~+4pp) TRIGGERED — delta0.16 fell.
  - **Mechanism verdict (parts 6-7)**: COVERAGE-WINDOW-SHIFT, not density-invariance. Entropy slid the competence window up ~one density step (flattened the 0.08->0.12 cliff, +11pp at delta0.12) at the cost of the most-cluttered regime. Reaction-law NOT density-invariant; braking-gain slope collapses 0.12->0.16; at delta0.16 the 0.5-1.0m band saturates/inverts. delta0.16 failures are **collision-dominated (29%), ZERO timeouts, charging-through-SINGLE-obstacles at +68% closing speed** (70% of delta0.16 collisions are 1-2 obstacle / low-clutter, not physically cornered).
  - **Part-7 next-experiment call (verbatim seed for B2)**: "The real test is a single-knob A/B that attacks closing-speed commitment directly: a reward or objective term that penalizes high closing-velocity at short obstacle range (or shapes the braking law), holding everything else fixed, with the falsifier being that delta=0.16 success must rise >=~+4pp WITHOUT giving back delta=0.12 — i.e., a genuine lift, not another window-slide." Converges with d07/d11's independent reactive-commitment finding.

## 4. Cross-stream R5 cards relevant to this stream
- d10-B1 part 7 explicitly notes the delta0.16 reactive-commitment finding "converges with d07/d11's independent finding." d07-B1 is `analyzing` (no part 7 yet); d11-B1 is `running` (composite 47.28, no part 7 yet). No completed sibling card has a part-7 that materially redirects this slot. Treated as light-scan corroboration only, not a new lever.

## 5. Reopen candidates in this stream
None. d10-B1 is the only prior d10 card; it is `complete` (not skipped), `reopen_candidate=false`.

## 6. What is UNKNOWN (the open questions kkanbu's proposal should address)
- **Champion / target**: per §12.7 later batches re-target the highest-composite `complete` card across all streams. As of brainstorm time the completed cards are d10-B1 (84.80), d09-B1 (~77.6), and the re-anchored B0 cards; the higher-composite siblings (d06-B1, privileged_rl-B1, d09-B2) are NOT yet `complete` (reviewed/analyzing). So the current `complete` champion is **d10-B1 (84.80)**. kkanbu must return `anchor_reference` as the champion card_id.
- **The mechanism question d10-B1 left open**: is the delta0.16 collision tail closeable by directly targeting reactive braking COMMITMENT (closing-speed at short range) rather than exploration/representation — producing a GENUINE per-density lift, not another window-slide?
- **Form of the single knob**: exactly what the swept scalar coefficient multiplies (closing_speed*1[range<d_gate] vs closing_speed/range near contact), what the gate range d_gate is, and whether the gate/form are part of the fixed recipe or part of what's piloted. (The coefficient has no literature constant -> pilot range, not a pinned card hyperparameter.)
- **The two traps the falsifier must guard**: (a) ACTION-dependent penalty is NOT auto-invariant — verdict rests on the per-density falsifier; (b) MIRROR-IMAGE / global-slowdown trap — too-strong braking buys delta0.16 by regressing delta0.01-0.08, which is a fail not a fix. Does kkanbu's `expected_falsification` clause include both the "no delta0.12 giveback" AND a "no low-density regression" check?
- **Immutables**: confirm the reward-shaping term changes only the training objective (allowed §5) and varies a SINGLE swept coefficient, with no curriculum (training delta fixed at 0.04), no architecture change, core MLP intact, restore-continuation from pure_rl-B0's 014959 checkpoint as in B1.
