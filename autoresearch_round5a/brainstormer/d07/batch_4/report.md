# Brainstormer Report — Stream `d07`, Batch 4

**Stream**: d07 (hybrid — cross-stream CHAMPION line; privileged-obs teacher → LIDAR-student DAgger student wrapped in an inference-time collision-cone velocity regulator)
**Batch**: 4
**Total iterations**: 3 kkanbu turns (turn 1 = proposal truncated by token budget; turn 2 = kkanbu declined to fabricate its own truncated words; turn 3 = completion after the draft was pasted back). No new-context request; well under the 5-iteration cap.
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no d07 reopen candidates exist)

## Slot
- **Category**: mechanism-vs-artifact 2D operating-point sweep (eval-time filter grid).
- **Motivation** (kkanbu, verbatim): "I swept ONE axis of a genuinely 2D knob, and the whole τ=0.5 catastrophe is a decel-cap artifact, so the τ=1.5 peak is almost certainly conditional on DELTA_MAX=0.15. This is not about buying another point of composite; a score I can't explain mechanistically isn't a real result to me. The only question worth this slot: is that peak a genuine invariant of the reactive-operating-point mechanism riding a clean ridge, or an artifact of one unswept pilot constant? If the peak moves COHERENTLY along the surface, it's a mechanism; if it's fragile to DELTA_MAX, I've been reading an artifact."
- **Concrete config** (kkanbu, verbatim):
  - **Grid**: τ ∈ {1.0, 1.5, 2.5} s⁻¹ (drop the τ=0.5 catastrophe cell — confirmed rate-limiter over-fire, not information to re-buy) × DELTA_MAX ∈ {0.075, 0.15, 0.30, 0.60} m/s (half, the frozen value, 2×, 4×). "Optionally add τ=2.0 if a cell budget allows, but keep it to a 3×4 core for attribution."
  - **Held constant**: frozen d07-B1 armA champion weights; collision-cone geometry; A_DEC=2.0 / D_MARGIN=0.5 / LAMBDA_ENV=1.0; the six-density eval sweep + fixed composite weighting; the regulation FORM (projection-subtract — deferred). Same 3-seed eval-only, det flags ON. This is an eval-time reconfiguration of the safety filter on the FROZEN champion — kkanbu confirmed up front: "the swept object is the (τ, DELTA_MAX) filter grid on the FROZEN d07-B1 armA weights — an eval-time reconfiguration, no gradients, no checkpoint writes. Every cell is a measurement, not a training run." (The `collision_cone_filter.py` build already parameterizes `delta_max`; no new mechanism needed.)
  - **Ridge-vs-artifact CONTROL (an ANALYSIS design on the grid outputs, NOT a second lever)**: at the high-δ bands 0.12 and 0.16 that carry the composite weight, decompose each cell into the three per-episode event classes — collision→success FLIPS (rescues), success→collision GIVE-BACKS, and collision→FALL conversions (the class d10-B2 showed hides the real cost). Read the surface two ways: (i) hold DELTA_MAX=0.15, vary τ — does the rescue/give-back balance move with the GATE? (ii) hold τ=1.5, vary DELTA_MAX — does it move with the CAP? "If the argmax-composite ridge tracks τ coherently across DELTA_MAX values (peak stays near τ≈1.5 or shifts smoothly), it's a mechanism invariant. If the whole thing SHATTERS instead — the argmax-composite jumps to a different τ at every DELTA_MAX, the peak drifts monotonically WITH the cap rather than staying pinned to a τ band, and the rescue/give-back balance at δ=0.12/0.16 tracks the CAP not the GATE — then I've been reading a decel-cap artifact, and τ=1.5 was never a mechanism, just the value that happened to sit on top of DELTA_MAX=0.15."
  - **Fall-rate guard**: rides the 0.12/0.16 cells explicitly — "at every cell I watch collision→FALL conversions at δ=0.12 and δ=0.16, and a cell that 'wins' composite while quietly converting collisions into falls is disqualified as a rescue, not credited."
- **Expected outcome** (kkanbu, verbatim): "the frozen cell (τ=1.5, DELTA_MAX=0.15) is near or at the surface max, so composite is what moves — and my honest prediction is that NO cell cleanly beats 92.43 ± 0.69 outside its CI. I expect the τ=1.5 column to stay high and roughly flat across DELTA_MAX (a ridge along τ, not a spike at one cap) if it's a real mechanism; halving the cap (0.075) should over-brake and cost the low-δ bands, while 2×/4× (0.30/0.60) should re-open the d10-B2 collision→fall tail at δ=0.16. If instead the max marches with DELTA_MAX, the '92.43' was an artifact. I'm not chasing a higher number here — I'd rather confirm the peak is a coherent ridge than buy a point I can't explain."
- **Expected falsification** (kkanbu, verbatim): "Hypothesis H (that the τ=1.5 composite peak is a genuine invariant of the reactive-operating-point mechanism, not a DELTA_MAX=0.15 artifact) about stream d07 is FALSIFIED if the argmax-composite τ does not stay within one grid step of τ≈1.5 across the DELTA_MAX ∈ {0.075,0.15,0.30,0.60} sweep — i.e. if the peak τ shifts by ≥ one grid step as the cap changes."
- **Immutables self-check**: pass — all 8 §5 immutables respected. Positive evidence per item:
  1. Perception LIDAR-only: the filter reads only the 64-beam LIDAR from obs to compute the cone gate; no depth/camera/RGB added — OK.
  2. Locomotion frozen: eval-only, zero gradients; the joint-controller checkpoint is untouched — OK.
  3. Env fundamentals fixed: physics, 30×30 m room, obstacle-generation logic all unchanged; only the inference-time filter parameters vary — OK.
  4. Eval pipeline fixed: every grid cell runs the identical six-density sweep {0.01,0.02,0.04,0.08,0.12,0.16} with the fixed composite weighting [1,1,1,1.5,2,2.5]/9.0 — kkanbu explicitly held "the six-density eval sweep + fixed composite weighting" constant; the swept object is filter params, not the eval pipeline — OK.
  5. Training-data scale fixed: no training and no data generation occurs; the champion was distilled previously at 10k-scale, nothing regenerated or scaled — OK.
  6. Core MLP (512,256,128) immutable: the frozen champion core is byte-identical; the collision-cone filter is an external output post-processor, not a network module — OK.
  7. Env = Go1NavigationForestEnvV5: all eval cells run on V5 — OK.
  8. No curriculum: NO training occurs at all (eval-time filter grid), so no training-time obstacle-density schedule is possible; the multi-density eval is the fixed evaluation pipeline, not a training-time curriculum — OK.
  Legality note: kkanbu confirmed unprompted that no cell requires training ("no gradients, no checkpoint writes"), so the "frozen champion" framing holds and immutable #8's "train δ=0.04 only" clause is vacuously satisfied. No immutable was flagged; no revision needed.
- **Anchor reference**: `["privileged_rl"]` (kkanbu, verbatim). Valid per §4.5 d07-hybrid policy: a 1-element list of a paradigm stream name that is non-provisional and non-abandoned (privileged_rl anchor mean 85.83); matches the champion's teacher lineage (privileged-obs teacher → LIDAR student) and is consistent with parent d07-B3. Threshold = 85.83 (the operative bar to contextualize against is the current champion cell 92.43, which already clears it).
- **Source iteration**: [iteration_3.md](iteration_3.md) (schema fields (c)-artifact-signature through (f)); proposal opened in [iteration_1.md](iteration_1.md).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d07-B3 `reopen_candidate: false`; no d07 card carries a reopen flag) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | mechanism-vs-artifact 2D operating-point sweep (eval-time filter grid) | (τ∈{1.0,1.5,2.5} × DELTA_MAX∈{0.075,0.15,0.30,0.60}) grid on the FROZEN d07-B3 champion filter, 3-seed eval-only, with a per-density (δ0.12/0.16) rescue/give-back/fall event-class control that tests whether the τ=1.5 peak is a coherent ridge or a DELTA_MAX=0.15 artifact | filled |
