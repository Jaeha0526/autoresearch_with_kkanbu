# Summary So Far — Brainstormer, Stream `d10`, Batch 3

## 1. This stream-batch's websearch findings
(`websearches/d10/batch_3/report.md`, kkanbu reachable both turns, profile `scientist`, learn=False)
- **Inverse-TTC gate form confirmed**: TTC = closest-beam range / closing-speed; the penalty form is `∝ closing_speed/range` (or an EXPONENTIAL proximity gate as the smooth alternative to B2's hard `1[range<1.0m]` indicator). Single A/B axis = the scalar coefficient; PILOT it (small range-sweep) — no literature constant transfers (AAMAS-2023 Tfresh, Nature-2025 exponential proximity penalty). [`iteration_1.md`]
- **Decel-budget is empirical, NOT borrowable**: term-3 search was a DEAD END for legged robots — no published quadruped commanded-decel constant (only automotive AEB ~5 m/s², transfer-limited). The frozen loco controller's absorbable-decel budget must be MEASURED empirically. [`iteration_1.md` term 3]
- **kkanbu RULED OUT a second knob**: the field method to bound brakes (Lipschitz-Constrained Policy / jerk-smoothness / hard control-limit) would be a NEW MECHANISM → paradigm/architecture change, violating d10's tuning-by-negation (§5/§12.7). So decel/jerk bounding is to be treated only as a **DIAGNOSTIC FLAG** (the fall-rate guard), not a second tunable knob. Slot stays a **single-coefficient** soft inverse-TTC penalty. [`iteration_2.md` ENOUGH]
- **STRATEGIC TENSION flagged for the brainstormer** (escalated, see §6): §12.7 says d10-B3 re-targets the CHAMPION (d07-B1 armA, a privileged-teacher→LIDAR-student DAgger DISTILLATION), but the TTC reward-shaping lever is a PPO lever that does not transfer to a BC/DAgger objective. Choice (i) grind inverse-TTC on d10's OWN pure_rl PPO lineage (natural home, ~3pp below champion) vs (ii) re-target a tunable hyperparameter of the distillation champion (but d11-B2 already swept DAgger-beta).

## 2. Project conventions for this stream (program.md §12.7 + §5 tuning-by-negation, verbatim)
- §12.7: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- §12.7: "**Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time (read from the maintainer's `index.md`). Tuning still touches only hyperparameters, so any champion — including a d08/d09 exotic — is a legal target (grind its hyperparameters, not its architecture)."
- §12.7: "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."
- §5: "**Reward structure (RL only)** — shaping terms, collision weighting, curricula" are freely changeable; but tuning-by-negation forbids "new losses."
- ADR 0009 / program.md L246: "d10/d11: card_id — ... later: the current champion card; bar = champion card's composite (mean ± CI)."

## 3. Within-stream prior cards (R5)
- **d10-B1** (`experiment_cards/d10/batch_1/B1.json`) — entropy_cost 0.000172→0.005 (constant), restore-continuation. Composite **84.80 ± 1.22**. FALSIFIED as a coverage-window-slide: +11pp at δ0.12 bought by −3pp at δ0.16; reaction law not density-invariant. Anchor_reference: itself the prior tuned candidate.
- **d10-B2** (`experiment_cards/d10/batch_2/B2.json`, COMPLETE, parts 1-7) — BLUNT closing-speed penalty `-k·closing_speed·1[range<d_gate=1.0m]`, single-scalar k sweep on pure_rl-B0 014959 restore recipe. Composite **84.30 ± 0.42** (k=0.5 peak) → **FALSIFIED**. Mechanism (parts 6/7): as k rises at δ0.16, collisions fall MONOTONICALLY (40→23→15→13%) but FALLS rise MONOTONICALLY (1→9→16→19%); success FLAT ~68. The penalty is REAL but UNTARGETED — it converts collisions→FALLS not successes, because hard decel exceeds the frozen loco controller's absorbable-decel budget (braking-induced tip-over). Failure-set core/union = 0.12 (LOW) → ~68-70 is a **RESCUE/RUIN balance point**, NOT a fixed coverage wall.
- **d10-B2 part-7 IS the explicit prescription for B3** (verbatim): "GATE the penalty on the conflict signal itself (rate-of-range-closure / inverse-TTC) rather than on raw closing-speed-at-short-range, AND cap the commanded deceleration to the loco-controller's measured absorbable budget so the rescue can't tip into a fall. Hold the gate form fixed, sweep the one new selectivity scalar, same restore recipe. The two-sided falsifier stays: δ0.16 must rise ≥+4pp without δ0.12 giveback and without low-band regression — but now I'd add the explicit fall-rate guard, since this experiment taught me the giveback hides in falls, not collisions."
- Stream anchor: no `state/anchors/d10.json` (tuning stream, no batch-0 anchor); the bar is the cross-stream champion per §12.7.

## 4. Cross-stream R5 cards relevant to this stream
- **d07-B1 armA = 87.28 ± 0.56** (CHAMPION, `experiment_cards/d07/batch_1/B1.json`) — privileged-teacher→LIDAR-student DAgger distillation; this is the §12.7 re-target (bar). `index.md` logs a TIE with **d11-B2 = 87.96 ± 0.83** (DAgger-beta sweep, same lineage). d10's own PPO lineage tops out at 84.30–84.80, ~3pp below.
- Sibling note (from orchestrator): d07-B3 / d11-B3 pursue the same closing-speed / conflict-gate lever via different paradigms. (Light scan; no other card's part 7 directly attacks d10's δ0.16 tail beyond the closing-speed axis already in d10's own lineage.)

## 5. Reopen candidates in this stream
None. (No d10 prior-batch card carries `reopen_candidate: true`.)

## 6. What is UNKNOWN (the questions kkanbu's proposal must resolve)
1. **STRATEGIC TENSION (upstream of slot form)**: §12.7 re-targets the champion (a DAgger distillation) but the inverse-TTC lever is a PPO reward-shaping lever. Does B3 (i) grind the inverse-TTC lever on d10's OWN pure_rl PPO lineage and score it against the champion 87.28 bar, or (ii) re-target a tunable hyperparameter of the actual distillation champion? This choice is upstream of the search topic.
2. **The exact gate form**: inverse-TTC penalty `∝ closing_speed/range` vs an EXPONENTIAL proximity gate as the smooth replacement for B2's hard `1[range<1.0m]` indicator — which, and with what fixed range/TTC reference?
3. **The single swept coefficient**: which scalar is the A/B axis (the inverse-TTC penalty coefficient), and over what pilot range?
4. **The decel-cap question (immutables-sensitive)**: B2 part-7 prescribes "cap commanded deceleration to the loco budget," but the websearch found that adding a jerk/decel bound as a SECOND knob is a new mechanism violating tuning-by-negation. Is the decel-cap (a) a tunable parameter of the reward term (allowed single-axis), (b) folded into the gate form (no extra knob), or (c) demoted to a DIAGNOSTIC-only fall-rate guard in the falsifier? This is the §5-immutable #2 (frozen loco) + tuning-by-negation hinge.
5. **The two-sided + fall-guarded falsifier**: per-density δ0.16 must rise ≥+4pp WITHOUT δ0.12 giveback AND WITHOUT low-band (δ0.01–0.08) regression AND without buying δ0.16 in induced falls.
