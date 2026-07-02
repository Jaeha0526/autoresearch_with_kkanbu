# Websearch Report — Stream `d11`, Batch 4

**Stream**: d11
**Batch**: 4
**Total iterations**: 2 (1 search turn + 1 terminal ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (2 succeeded on arXiv html; 1 failed on binary PDF)
**Cap hit**: no (terminal ENOUGH on turn 2; 5-iteration cap not reached)
**kkanbu unreachable events**: 0 (HEALTHY this session; profile=scientist verified)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (it would call ENOUGH if these came back clean):
- "control barrier function safety filter frozen learned policy inference-time velocity"
- "density-invariant geometric speed limit reactive collision avoidance LIDAR"
- "legged robot deceleration limit admissible braking frozen locomotion controller"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: the field treats a velocity safety filter as a runtime CBF-QP that
    minimally modifies an arbitrary FIXED nominal policy's action (no retraining) — a
    NAMED distinct runtime component, not a policy hyperparameter. [arXiv 2410.11157]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: clearance-conditioned velocity scaling ("progressively scales base
    velocity as the robot approaches") + collision-cone approach-gating are established
    geometric primitives; the exact "density-invariant" phrasing is ours. [arXiv 2309.09393; MDPI RS 12(6):975]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: legged bodies have a bounded admissible decel/braking authority under
    actuation-torque limits (the absorbable budget the cap must respect); no paper frames
    the loco layer as literally "frozen" while a higher layer caps speed. [arXiv 1903.08327; arXiv 2212.00683]

### Turn 2 — terminal
**kkanbu replied ENOUGH** → see [iteration_2.md](iteration_2.md). Reasoning: the three
terms grounded the three load-bearing primitives (post-hoc minimal-modification filter;
clearance-conditioned velocity scaling with cone-gating; bounded admissible decel budget).
The literature gives a FORM, never a transferable coefficient — and the absence of a named
"policy-hyperparameter" framing for the wrapper IS the divergence that's the project's own.

## Citations summary
- [Knödler et al. 2024, "Safety on the Fly: Constructing Robust Safety Filters via Policy
  Control Barrier Functions at Runtime"] arXiv 2410.11157 — https://arxiv.org/html/2410.11157
  — used in: iteration_1 Term 1 (WebFetch-VERIFIED: CBF-QP minimal modification of a fixed nominal policy)
- [Knödler et al., RA-L, "Constructing Robust Safety Filters via Policy CBFs"] —
  https://autonomousrobots.nl/assets/files/publications/25-knoedler-ral.pdf — used in: iteration_1 Term 1 (RPCBF; safety for any unsafe nominal policy)
- [arXiv 2404.12329] "Practical Considerations for Discrete-Time Implementations of
  Continuous-Time CBF-Based Safety Filters" — https://arxiv.org/pdf/2404.12329 — used in: iteration_1 Term 1
- [safe-control-gym, arXiv 2109.06325] "A Unified Benchmark Suite for Safe Learning-based
  Control and RL in Robotics" — https://arxiv.org/pdf/2109.06325 — used in: iteration_1 Term 1
- [Reactive Base Control for On-The-Move Mobile Manipulation, arXiv 2309.09393] —
  https://arxiv.org/pdf/2309.09393 — used in: iteration_1 Term 2 (progressive velocity scaling with clearance)
- [Collision-cone reactive avoidance, MDPI Remote Sensing 12(6):975] —
  https://www.mdpi.com/2072-4292/12/6/975 — used in: iteration_1 Term 2 (approach-cone gating)
- [Omni-Perception, arXiv 2505.19214v2] — https://arxiv.org/html/2505.19214v2 — used in:
  iteration_1 Term 2 (WebFetch-VERIFIED CONTRAST: end-to-end learned velocity-blending, NOT a frozen wrapper)
- [Walking with Confidence: Safety Regulation for Full Order Biped Models, arXiv 1903.08327]
  — https://arxiv.org/pdf/1903.08327 — used in: iteration_1 Term 3 (actuation-torque-limited admissible decel)
- [On Terrain-Aware Locomotion for Legged Robots, arXiv 2212.00683] —
  https://arxiv.org/pdf/2212.00683 — used in: iteration_1 Term 3 (kinematic + torque decel budget)

## Dead ends
- Literal phrase "density-invariant geometric speed limit" → no named paper. NOT wasted:
  the per-step collision-cone + monotone velocity-scaling primitives independently support
  the invariant-by-construction form; the absence of a single named result confirms the
  density-invariance-by-geometry framing is novel territory (consistent with d11-B2's prior
  "density-invariance vs coverage has no direct paper hit").
- "frozen loco controller while a higher layer caps speed" → no result frames the
  composition literally. The decel-budget concept is established; the frozen+capped
  composition is the project's contribution, not a borrowable result.
- WebFetch on arXiv 2309.09393 (Reactive Base Control) → returned binary PDF, no text
  extracted. Finding taken from the indexed search snippet only (no deep quote claimed).
  (arXiv /html/ fetches succeeded — 2410.11157 and 2505.19214 were verified in full.)

## For the brainstormer
- **Technique is grounded and buildable.** The B4 cap decomposes into three field-recognized
  primitives: (1) a post-hoc CBF/safety-filter that minimally modifies a FIXED nominal
  policy's commanded action at runtime (arXiv 2410.11157; the canonical CBF-QP form
  min‖π_filt − π_nom‖² s.t. barrier constraint); (2) clearance-conditioned monotone velocity
  scaling fired only when the closing vector enters the obstacle cone (Reactive Base Control
  2309.09393 + collision-cone geometry); (3) a bounded admissible decel budget the frozen
  loco layer can absorb (Walking-with-Confidence 1903.08327) — this is the exact guard
  against d10-B2's collision→fall conversion. The literature gives the FORM; the single
  clearance-scaling scalar (and the gate's inverse-TTC threshold) must be PILOTED, not borrowed.
- **Density-invariance-by-construction is plausible but UNNAMED in the field.** No paper
  ships a "density-invariant geometric speed limit"; the invariance rests on the cap being
  pure per-step geometry (identical form at every δ). Treat it as the project's hypothesis,
  validated only by the two-sided per-density falsifier — not by a borrowed invariance proof.
- **Carry B3's two-sided falsifier UNCHANGED**: δ=0.16 must rise ≥ +4pp (vs champion tail 74.3)
  WITHOUT giving back δ=0.12 AND with no regression at δ=0.01–0.08 AND with FLAT δ=0.16
  fall-rate. The fall-rate guard is non-negotiable — it is exactly the d10-B2 failure mode
  the decel-budget bound exists to prevent. Re-target champion **d07-B1 = 87.28 ± 0.56**;
  any composite inside [86.89, 88.00] is seed/eval noise.
- **Calibration carry-over from B3 part 6**: the gate-relevant pre-contact state is RARE in
  step-time (~0.3% of steps) yet decides ~24% of δ=0.16 outcomes; B3's INV_TTC_CRIT=5/s sat
  at the ~99.8 percentile (near-empty footprint). A closed-loop cap must trigger in the
  ANTICIPATORY band (clearance ~0.3–0.6 m, moderate inverse-TTC, ~0.37% of states) — early
  enough to brake, not after contact. Pilot the gate threshold so the cap actually fires
  pre-contact, or B4 repeats B3's near-identity null.
- **The field's named ALTERNATIVE is end-to-end learned avoidance** (Omni-Perception
  2505.19214: velocity-blending reward inside the policy). The B4 thesis deliberately does
  NOT do this — it holds the policy fixed so any gain is unambiguously attributable to the
  invariant construct. Worth stating explicitly in the slot as the contrast that motivates
  the frozen-wrapper choice.

## ⚠️ LEGALITY FLAG FOR THE BRAINSTORMER (surfaced, NOT resolved by websearcher)
- d11 is a §12.7 tuning stream ("no new losses, no new paradigms, no architectural changes;
  network core immutable; any other hyperparameter is fair"; later batches re-target the
  champion). The B4 cap is an INFERENCE-ONLY post-hoc geometric speed-cap MODULE — it is NOT
  a hyperparameter of the existing d07 recipe; it adds no loss and no training-time change,
  but it DOES add a new runtime component to the deployed control stack.
- **The search SHARPENS but does NOT resolve the legality call.** Field framing cuts both ways:
  the literature uniformly NAMES this construct a DISTINCT runtime component (a "safety filter"
  / "runtime shield" / CBF-QP wrapper around an arbitrary nominal policy) — never a
  hyperparameter of the policy. So an honest reading is that the field itself treats it as a
  SEPARATE MODULE, which cuts AGAINST counting it as "tuning-by-negation." Counter-reading:
  it touches no training, no loss, no weights, no architecture of the policy — it is a
  deterministic eval-time post-processing of the commanded action, arguably outside the
  "architecture" the negation protects.
- **Precedent to weigh: d10-B4**, where a websearch-suggested NEW LOSS was rejected as illegal
  and a genuine EXISTING scalar was chosen instead. The brainstormer + kkanbu must decide
  whether the inference-only cap is (a) legal tuning, (b) illegal new module requiring a
  different, genuinely-existing-knob lever, or (c) legal only if reframed as a parameter of
  an already-present component. Also note §12.7's "eval pipeline immutability — no carveout to
  modify eval locally": if the cap is implemented in the eval/deploy path, confirm it is a
  policy-side wrapper (part of the shipped controller) and NOT an edit to the immutable
  six-density evaluator. THIS IS THE GATING QUESTION FOR THE SLOT — resolve it before building.
