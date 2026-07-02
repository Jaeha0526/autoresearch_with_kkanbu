# Brainstormer Report — Stream `d07`, Batch 2

**Stream**: d07
**Batch**: 2
**Total iterations**: 2 (kkanbu turns; turn 1 truncated by output cap, turn 2 completed the proposal)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in stream)

## Slot
- **Category**: angular-motif-holdout-diagnostic (PVR scene-motif split, single-axis).

- **Motivation** (kkanbu, verbatim): "This is exactly the control I reach for — deliberate constraint as a scientific instrument. armA's ID response surface tells me nothing, because a memorizing circuit and a generalizing one trace identical paths in-distribution and diverge only OOD; that's the grokking-transferability point and it's load-bearing here. So I refuse to read 'armA looks invariant at delta0.04' as evidence of anything. The only thing that distinguishes a genuinely density-invariant reactive circuit from a memorized union of delta=0.04 angular patterns is whether OOD competence survives on a motif arrangement the buffer never assembled. By holding out one motif FAMILY while keeping every constituent motif individually seen, I strip away the 'it just saw enough variety' explanation — surviving generalization must then come from a real composed circuit, not coverage."

- **Concrete config** (kkanbu, verbatim, parts (i)-(iv)):
  - (i) Motif + provably-fair split: "An angular obstacle motif is the LOCAL bearing-geometry signature of obstacles as the 64-beam LIDAR sees them in the student's immediate decision horizon — operationally, I bin obstacles within a reactive radius (say ~3-4 m) by their relative-bearing arrangement: e.g. a near-front pair straddling heading, an off-set lateral funnel, a staggered diagonal gate, a single-near-front blocker, etc. Each scene at delta=0.04 gets a discrete motif label from its dominant local angular configuration at decision points. I partition the motif label set so the held-out FAMILY is a COMBINATION (a co-occurrence / sequence of motifs, or a specific bearing-symmetry class) whose every component motif appears individually in the training family — train the union, hold out the conjunction. That's the PVR template precisely. To make it provably fair I run the scene-similarity metric (2306.04910): the held-out family must sit a bounded distance from the training family — far enough that the exact arrangement is genuinely novel, near enough that it's reachable by composition (not a degenerate config that's trivially easy or physically impossible). I'd fix a similarity band and report it, not eyeball it."
  - (ii) Two arms + held-fixed: "Two arms, differing ONLY in which scenes the DAgger buffer samples: armA-in-family = the d07-B1 champion recipe, buffer draws from the full motif union including the held-out family; armA-holdout = identical recipe but the buffer NEVER samples the held-out arrangement (its components still appear individually). Held fixed: same privileged_rl-B0 teacher, identical query budget / buffer size, identical 3 seeds, frozen locomotion, immutable core MLP (512,256,128), fixed delta=0.04 throughout — this is a scene-construction split, not a density or curriculum change."
  - (iii) Eval: "both arms run the full six-density sweep, but the diagnostic read is success on the HELD-OUT motif family specifically at delta0.12 and delta0.16 — the OOD tail I weight most heavily."
  - (iv) Secondary diagnostics (corroborating only, NOT the falsifier): "The efficiency signature (2309.02390) — sample/skill-acquisition efficiency, how few demos/updates it takes ... to reach its OOD-tail competence ... if invariance is genuine, the [holdout] arm should reach the tail more efficiently than the coverage-matched control. And the cheap internal-state probe (2506.21551) — a linear readout on the core MLP's hidden activations testing whether training-density is decodable ... if features are density-invariant by construction, density should become HARDER to decode ... But neither can FALSIFY the hypothesis. The falsifier lives entirely in the per-density held-out success metric."

- **Expected outcome** (kkanbu, verbatim): "The metric that should move is the holdout-trained arm's success on the held-out family at the delta0.12/0.16 OOD tail. The right baseline is the in-family-trained arm's OWN success on that same held-out family — that's the genuine-invariance bar. Genuine invariance means the holdout-trained arm closes most of the gap: I expect its delta0.16 success to land within ~4pp of the in-family arm's delta0.16 success on that family (vs the privileged_rl cliff, where delta0.16 collapses to ~64%), with the coverage-matched control NOT closing that gap. The point of the design is the contrast, not the absolute number."

- **Expected falsification** (kkanbu, verbatim — operative clause): "The density-invariance hypothesis about stream d07 is FALSIFIED if, at the delta0.12/0.16 OOD tail, the holdout-trained arm's success on the held-out family DROPS by more than Delta=4pp (composite-point) relative to the in-family-trained arm's success on that same held-out family — i.e. the gap behaves like memorized-union (substantial drop) rather than genuine-invariance (no substantial drop) — across 3 seeds, requiring the 95% CI on the per-arm difference to exclude zero." (kkanbu's verbatim trailing sharpening clause uses the B1 carry-over terms "head arm" / "coverage-matched control"; per iteration_2.md the B2 arms are the in-family-trained and holdout-trained arms, both raw-LIDAR. The operative falsifier is the quoted main sentence.)

- **Immutables self-check**: pass — all 8 program.md section 5 immutables respected (positive evidence in iteration_2.md). 1 LIDAR-only (both arms raw 64-beam, no depth/camera); 2 loco frozen (DAgger into student core, teacher = privileged_rl B0, loco untouched); 3 env fundamentals fixed (motif split SELECTS which delta=0.04 scenes the buffer samples, not the generation logic); 4 eval pipeline fixed (full six-density sweep, held-out-family success is a post-hoc stratification); 5 data scale fixed (matched query budget/buffer, ~10k-scale); 6 core MLP (512,256,128) immutable (dead APRL head dropped, no new module); 7 env = V5; 8 no curriculum (delta=0.04 fixed throughout for BOTH arms; static scene-construction split, not a within-run schedule). No violation flagged.

- **Anchor reference** (kkanbu, verbatim): [privileged_rl, pil_control] — "privileged_rl (85.83) is the teacher's paradigm and the sharp-cliff case the hybrid directly targets, so it sets the relevant bar; pil_control as the second LIDAR-only distillation reference." (Both non-provisional, non-abandoned; ADR 0009 d07 list of 1-2 paradigm streams; threshold = max referenced anchor mean = privileged_rl 85.83.)

- **Source iteration**: [iteration_2.md](iteration_2.md) (proposal completed turn 2; opening parts (i)-(iii) + motivation/category in [iteration_1.md](iteration_1.md)).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

d07-B1 `reopen_candidate: false`; the APRL KNN invariance head (armB) is declared dead-for-this-encoding in B1 part 7, not a reopen candidate.

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | angular-motif-holdout-diagnostic | PVR-style scene-motif sub-family holdout: in-family-trained vs holdout-trained DAgger (both raw-LIDAR, privileged_rl-B0 teacher, fixed delta=0.04), differing only in whether the buffer samples the held-out angular-motif arrangement; verdict = does delta0.12/0.16 success on the held-out family survive (genuine invariance) or drop >4pp (memorized union). | filled |
