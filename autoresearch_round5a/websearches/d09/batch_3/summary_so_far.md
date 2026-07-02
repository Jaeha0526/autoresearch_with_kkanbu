# summary_so_far — Stream `d09`, Batch 3

## Current state relevant to this stream

d09 is a **paradigm-DISCOVERY** stream (d08/d09, program.md §12.6): **anchorless**
(`anchor_reference = null`); the bar is each card's `expected_falsification` clause,
not a paradigm anchor. Reference points: the d09-B1 **OFF arm** (LIDAR-Attention +
3-step action-history velocity student, λ=0) is the strong in-stream baseline —
composite **77.6** (non-det), 69% @ δ=0.16. The current cross-stream **champion is
d07-B1 ≈ 87.28**. Strongest paradigm anchors for context: privileged_rl 85.83,
pure_rl 83.0, pil_control 78.72 (`state/anchors/*.json`). Any d09 claim within
seed/MJX noise (~10pp non-det drift band) of 77.6 is not a real improvement.

**Two FALSIFIED batches, both informative:**

- **B1** (`experiment_cards/d09/batch_1/B1.json`): predictive occluded-LIDAR
  occupancy-completion aux head around the frozen core. ON=46.1 vs OFF=77.6 —
  FALSIFIED *with opposite sign*. Lesson (part 7): the aux head genuinely learned
  occupancy (BCE 0.69→0.41) yet the policy drove straight into trees — perception
  fidelity and avoidance behavior are **decoupled**. Avoidance competence lives in a
  **high-gain committed goal-following CONTROL circuit**, not instantaneous LIDAR
  reactivity. Any shared-trunk aux objective steals control gain.

- **B2** (`experiment_cards/d09/batch_2/B2.json`): HyRL-style **downstream** vyaw
  hysteresis deadband on the frozen OFF core (zero gradient into core). FALSIFIED:
  best db_0.8=77.06 < OFF 77.6; lift was uniform +1-2pp (smoothing), not
  OOD-concentrated. Mechanism (part 6): the frozen policy emits **zero decisive
  reversals** (|vyaw|>0.8 never occurs) — there is **no topological-flip event class
  to commit to**; 95.7% of suppressed counter-commands are sub-0.4 vyaw jitter, ~97%
  off the obstacle decision-shell. A zero-gradient downstream filter provably cannot
  own the tail.

**Dominant failure mechanism (B2 part 7, the smoking gun)**: the d09 OOD-tail
failure is **UPSTREAM** in perception/control. At the danger shell the **braking
response COLLAPSES in clutter** — vx drops to 0.86 (braking) at the 0.75 m shell at
δ=0.04 but stays ~0.95 (no brake) at δ=0.16; the **turn-away gradient is HALVED**
(d|vyaw|/ddist −0.120 @ δ0.04 → −0.061 @ δ0.16). OOD danger-shell behavior =
**un-braked charge + muted turn ⇒ collision** when turn-room is scarce. Failure mode
is collision-dominated and monotone in density (zero falls, ~zero timeouts at high δ).

## Round thesis context

The δ=0.16 tail = **clearance-awareness + forward-speed/closing-speed** competence;
a blunt collision penalty fails → the named lever is **TTC-gating** (time-to-contact /
closing-speed). d09's behavioral signature is the **L/R sign-reversal flip-flop near
obstacles** (decision stability under perceptual symmetry — the MAF/oscillation case
study, §13.6, which V5 action-history was meant to instrument-and-solve).

## Relevant prior websearch reports

- **batch_1** (`websearches/d09/batch_1/report.md`): committed to predictive obstacle-
  GEOMETRY aux; precedents GBlobs (2503.08639), ATPPNet (2401.17399), Fang 2023
  (2310.06089), Ni 2024 (2406.17718). That territory is now FALSIFIED (B1).
- **batch_2** (`websearches/d09/batch_2/report.md`): committed to amplifying the
  committed control circuit; HyRL (2204.00654), PIC (2103.02287), PCGrad (2001.06782),
  DAAC. The *downstream* instantiation is now FALSIFIED (B2); HyRL/PIC as a post-hoc
  filter is dead for this competence.

## Known open questions

1. Is OOD-tail competence a **density-invariant perception** property — does it need a
   gradient INTO the representation (distance-sorted KNN slots / permutation-invariant
   set encoding, invariant *by construction*) rather than any post-hoc filter? (B2
   part-7 proposed minimal experiment.)
2. Can the **braking-collapse + halved-turn-gradient** be restored at δ=0.16 — and is
   it a closing-speed/TTC-gating problem rather than a sign-commitment problem?
3. If commitment is still the right frame, it must enter **with a gradient into the
   circuit** (training-time decisiveness/commitment objective), since the downstream
   filter is falsified — what mechanism commits the L/R sign without stealing control
   gain (B1 lesson)?
