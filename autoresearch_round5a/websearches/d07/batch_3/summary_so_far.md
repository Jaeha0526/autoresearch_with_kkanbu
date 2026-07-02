# Summary so far — Stream `d07`, Batch 3

## Current state relevant to this stream

d07 is the CHAMPION stream (privileged-teacher → LIDAR-student **DAgger distillation**, `dagger_student` architecture, teacher = `privileged_rl-B0` ckpt). The within-stream benchmark is the d07-B1 armA champion = **composite_weighted 87.28 ± 0.56** (3-seed, CI [86.72, 87.84]; `experiment_cards/d07/batch_1/B1.json`). There is no `state/anchors/d07.json` (hybrid stream); the card anchor_reference is `privileged_rl` (85.83). Any claim inside the champion CI is seed noise, not an improvement.

**B2 result (`experiment_cards/d07/batch_2/B2.json`, COMPLETE)**: a PVR-style conjunction holdout (train the LEFT/RIGHT/FRONT motif union, hold out the GATE conjunction) came back **TIED** — pooled OOD-tail Δ(holdout−in_family) = +0.76pp, CI [−0.76,+1.52] includes 0; falsifier never triggered. The apparent δ0.16 variance asymmetry (holdout range 4.83 vs in_family 1.44) dissolved under mechanism analysis into a **3-seed sampling artifact over a shared knife-edge regime** (arms identical in geometry handling, operating point, and margin distribution).

**Dominant failure mechanism (B2 parts 6–7)**: at δ0.16 BOTH arms sit in an **intrinsic knife-edge regime** — ~76% of episodes thread within 0.3 m of an obstacle surface, ~32/100 episodes flip clip-vs-clear on closed-loop RNG, failures are **collision-count variance not behavior variance** (timeouts ~0, falls ~0), and the composite is RNG-dominated and decoupled from BC val-loss. Flip episodes sit at ~1/3 the clearance margin of stable-success episodes (flip median ~0.06 m vs ~0.22 m). B2 part-7 reframes the open question: **"is the δ0.16 ceiling a competence limit or a MARGIN limit?"** — the lever is the reactive operating point (closing-speed / clearance margin near contact), NOT scene coverage or composition.

## Relevant prior websearch reports

`websearches/d07/batch_2/report.md` committed the PVR/holdout territory and is now spent — its citations (PVR 2107.12580, grokking-transferability 2601.09049, scene-similarity fairness 2306.04910) addressed coverage-vs-invariance, which B2 RESOLVED. Only the **margin/clearance** thread carries forward: the B1 report flagged a "distance-sorted KNN obstacle slots + bounded summary scalars" density-invariant encoding (arXiv 2603.06729, "Don't Freeze, Don't Crash") as a safe-operating-range lever — that paper's closing-speed / safe-operating-range framing is now directly on-topic.

## Convergent cross-stream signal (margin lever)

Two sibling tuning streams independently circled the same lever and bound the design space:
- **d10-B2** (`experiment_cards/d10/batch_2/B2.json`, COMPLETE): a BLUNT PPO closing-speed penalty `-k·closing_speed·1[min_beam<d_gate]` got composite **84.30** (BELOW champion) and **converted collisions into FALLS** (δ0.16 falls 9/3/5% vs ~0 baseline). A naive penalty fails.
- **d11-B2** (`experiment_cards/d11/batch_2/B2.json`, COMPLETE): DAgger-beta sweep on the d07-B1 armA recipe got **87.96** — a marginal/statistical TIE with the champion (not a step-up).

## Known open questions

1. Can a TTC/clearance-**gated**, decel-capped, **fall-rate-guarded** closing-speed term thin the δ0.16 knife-edge mass (move outcomes out of the low-margin band) WITHOUT the d10-B2 collision→fall regression?
2. Is the δ0.16 tail a margin-physics FLOOR (no navigation circuit can learn out of it) or a learnable reactive-control gap?
3. What is the right reactive operating-point signal for a distilled LIDAR student — inverse-TTC, time-to-collision, or min-clearance margin — and how is it gated so braking only fires near genuine contact risk?
