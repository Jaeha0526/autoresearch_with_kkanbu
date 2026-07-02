# Summary So Far — Brainstormer, Stream `d06`, Batch 3

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d06/batch_3/report.md` (+ `iteration_1.md`, `iteration_2.md`). 2 turns, ENOUGH at turn 2, 0 kkanbu-unreachable. Converged cleanly on the B2 failure:

- **Targeting signal = bearing-CONSTANCY, not presence-in-cone.** Gate the d06-B3 term on the conflict signal itself — inverse-TTC / rate-of-range-closure (constant bearing + decreasing range, CBDR), frontolaterally biased, computed from LiDAR beams across consecutive frames. Direct fix for B2's 96%-ambient untargeted gate. Biological precedent: Drosophila LPLC1 circuit fires on bearing-CONSTANCY (PMC9177691) — a FORM-validator only (says what to shape on, not the coefficient). [cite: PMC9177691; Wikipedia "Constant bearing, decreasing range"]
- **Feasibility-window is field-stated**: closing-rate / expected-collision-time beats instantaneous distance because it encodes velocity (Tfresh AAMAS-2023; RUMOR; LSTM-anticipatory arXiv 2508.07941). This is why B2's late 1.1m range gate under-reacted to positive-vx-at-point-blank. Act in the ~4-6m FEASIBLE approach band, outside the cruise braking distance.
- **Decel cap via CaT (Constraints as Terminations, arXiv 2403.18765, deep-read confirmed)**: enforce the loco's ~1.64 m/s2 absorbable decel as a PPO-compatible *stochastic termination on remaining decel capacity* — no extra critic, minimal pipeline change — rather than another soft reward term. Structurally prevents the rescue brake from tipping into a fall ("giveback hiding in falls" guard).
- Carry-forward (verbatim from websearch): hold gate FORM fixed and pilot the single selectivity scalar (no transferable literature constant exists); keep the two-sided falsifier with explicit fall-rate guard.

## 2. Project conventions for this stream
Verbatim from program.md §12.6 and §5 (immutables table) — ground truth, not paraphrased:

- §12.6: "**d06-d07**: combination / improvement of the paradigm streams. Cross-paradigm hybrids (e.g., offline->online), architectural extensions on top of a paradigm result, or transfer of a paradigm mechanism to another paradigm. Kkanbu picks freely. Because streams run in parallel (§4.2), batch-1 designs from paradigm *priors* (blind to siblings); batches 2-4 fold in whatever sibling results have completed."
- §5 anchor convention (line 244): "`d06`, `d07` (hybrid) | list of 1-2 paradigm stream names | `max(referenced anchor means)` over **non-provisional, non-abandoned** references; anchorless (falsification clause) if none remain".
- §5 immutable (curriculum): "Training distribution is fixed throughout training (no curriculum learning). The training-time obstacle density (δ=0.04), room size (30x30 m), obstacle generation parameters, reward weights, and goal distribution must not vary across training steps within a single run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."
- §5 (reward, CHANGEABLE): "Reward structure (RL only) — shaping terms, collision weighting, curricula" are freely changeable (this is an RL stream, so a new shaping term is legal).
- §5 immutable (core): "Network hidden sizes for the core policy MLP: (512, 256, 128). Non-negotiable. Auxiliary modules around the core MLP may have their own dimensionalities — those are free."

## 3. Within-stream prior cards (R5)
- **d06-B1** (`experiment_cards/d06/batch_1/B1.json`): structural-vs-scheme density-invariance dissection — permutation/cardinality-invariant PointNet-style head (`fixed_vector`) on a strong-paradigm backbone. anchor_ref `[pure_rl, offline_rl]`. fixed_vector composite 79.20 ± 1.47, δ0.16 tail band 70.42. Left open whether tail = bearing-loss or reactive-commitment.
- **d06-B2** (`experiment_cards/d06/batch_2/B2.json`): fixed-order head on pure_rl PPO restore recipe + ONE swept soft inverse-TTC closing-speed penalty gated on shortest LiDAR beam (`closing_speed · 1[range < d_gate]`). anchor_ref `[pure_rl]`, threshold 83.00.
  - **5_actual_result**: 3-seed CONFIRM of coeff_2.0. Composite **85.61 ± 1.64** (RL recipe killed B1 BC dawdling -> mid-band lift). **But δ0.16 tail (falsifier M) = 69.67** (seeds 64/69/76) vs B1 tail 70.42 -> Δ=-0.75pp; vs pure_rl anchor δ0.16=73.0 -> -3.33pp. Tail COLLISION-dominated (~21% coll) + secondary FALL (~10%). Timeout ~0 everywhere. **Penalty did NOT lift the tail -> FALSIFIED.**
  - **6_analysis** (3-turn): (T1) Gate FIRES CONSTANTLY at δ0.16 (77% eps, ~870 gate-steps/ep); ZERO braking footprint (brake ratio 0.97 flat) — policy never commands a brake. (T2) **GATE IS UNTARGETED: only 4% of gate-firing steps actually approach the nearest obstacle (96% ambient/lateral)**; goal_progress (scale 50) dominates -> no braking even at coeff_10; higher coeff over-brakes WINNABLE mid-band (δ0.08 craters). (T3) Empirical loco decel p95=**1.64 m/s2** (p99=6.15 transient only). Robot ARRIVES AT GATE AT FULL SPEED (median 1.61 m/s). **94% STRUCTURAL at p95** (stop needs 0.78m, only 0.5m clearance) — the 1.1m gate fires INSIDE min braking distance -> too late by construction. YET upstream the robot was slow (~0.64 m/s) with ~6m geometric warning, then accelerated to full speed.
  - **7_gap_and_future**: "the thing to undo isn't the crash, it's the full-speed APPROACH... gate the inverse-TTC / closing-speed penalty on the UPSTREAM conflict signal — fire when an obstacle is in the ~4-6m approach band AND closing on a near-constant bearing (a cone/bearing-rate condition, not a distance gate), and cap commanded decel to the loco controller's absorbable ~1.64 m/s2 so the rescue can't tip into a fall. One swept selectivity scalar, everything else frozen at the B0/B1 restore recipe. Two-sided falsifier with the fall-rate guard: δ0.16 must rise >=+3pp WITHOUT a δ0.12 giveback, WITHOUT mid-band regression, and crucially WITHOUT the giveback hiding in falls."

NOTE: no `state/anchors/d06.json` (d06 uses paradigm anchors). B2 `recipe` block is null (recipe in `3_description`): restore-continuation from pure_rl B0 checkpoint, fixed-order head -> immutable (512,256,128) core, do NOT re-tune entropy, everything else at B0/B1 recipe.

## 4. Cross-stream R5 cards relevant to this stream
Surfaced via orchestrator cross-stream channel: this is the TRAINING-TIME upstream-shaping attack on the frozen-loco brake-ceiling tail that **d06-B2 / d10-B3 / d11-B3** all hit (quantified 0.78m-needed / 0.5m-available structural ceiling). **d11-B4 is concurrently testing an INFERENCE-TIME clearance cap** — complementary, not a duplicate (d06-B3 = training-time on upstream speed-commitment; d11-B4 = inference-time on clearance). No other stream's part-7 binds this slot.

## 5. Reopen candidates in this stream
none. (d06-B2 `reopen_candidate: false`; the contact-moment brake is explicitly closed in B2 part 7 — "I won't keep returning to it.")

## 6. What is UNKNOWN
The single sharp open question (from B2 part 7, armed with the websearch's validated form):

- **Is the δ0.16 tail closeable by penalizing the upstream ACCELERATION-into-warning** — suppressing the decision to commit to cruise speed while an obstacle is still ~4-6m out on a near-constant bearing — rather than braking at contact? B2 proved the contact-moment gate is dead (untargeted + geometrically too late); recoverable headroom lives UPSTREAM where braking authority still exists.
- **Open design choices for kkanbu to resolve:**
  1. EXACT upstream CBDR/TTC gate construction from LiDAR-only beams: does V5 obs (with action history) give consecutive-frame range access to compute per-beam range deltas / bearing-rate, or must the signal be reconstructed differently (e.g., env computes it internally during training, since the term is train-only)?
  2. The **single selectivity scalar** to sweep with gate FORM held fixed (bearing-rate tolerance? approach-band inner/outer radius? closing-rate threshold? — exactly ONE, clean single-axis attribution).
  3. **Decel cap: CaT-style termination vs decel-capped soft reward.** Websearch recommends CaT. Is a training-time stochastic termination on remaining-decel-capacity a §5-legal d06 move, or a new mechanism? (d06 = paradigm-discovery -> more latitude, but the immutables self-check must clear it.) Fallback if too large: decel-capped soft reward.
  4. The two-sided falsifier with explicit fall guard: δ0.16 >= +3pp WITHOUT δ0.12 giveback, WITHOUT mid-band regression, WITHOUT the giveback hiding in falls.
