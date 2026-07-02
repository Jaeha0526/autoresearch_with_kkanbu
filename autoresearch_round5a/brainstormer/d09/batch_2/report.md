# Brainstormer Report — Stream `d09`, Batch 2

**Stream**: d09
**Batch**: 2
**Total iterations**: 2
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: post-hoc commitment hysteresis on the velocity command (zero-gradient-into-core) — HyRL-style. (iteration_1)
- **Motivation** (kkanbu, verbatim): "B1 was a gift of an informatively-wrong result — it proved the avoidance competence lives in a high-gain committed goal-vector circuit, and that ANY shared-trunk objective steals that gain and drives the robot into trees it 'sees' richly. So the clean move isn't to add another objective at all — the surest way not to re-steal control gain is to touch the trunk with zero gradient. ... don't retrain the circuit, amplify the commitment it already expresses. The B1 forensics give the exact signature to target — OFF's command-change rises steeply as an obstacle looms (<1m swerve), and the OOD-tail failures are collision-dominated topological flip-flops, not a smoothness problem. So I commit the left/right sign specifically, not blanket smoothing — blanket smoothing is exactly the coverage-masks-competence trap, and d11 already showed blanket temporal tweaks don't recover the tail."
- **Concrete config** (kkanbu, verbatim): "Take the EXACT d09-B1 OFF arm (LIDAR-Attention + 3-step-action-history velocity student, lambda=0) — frozen, no retraining. Layer a HyRL-style hysteresis module strictly DOWNSTREAM of the core MLP output: it reads the core's commanded heading / lateral-velocity sign and applies a hysteretic deadband on the topological left/right-around-obstacle decision — once the policy has committed to passing an obstacle on one side, the sign-flip requires crossing a wider threshold to reverse. No gradient enters the core; locomotion stays frozen; perception stays LIDAR-only; training distribution untouched (this is a test-time module, immutable #8 is trivially safe). The single axis vs OFF is exactly this command-side hysteresis layer — one knob (the deadband width / dwell), nothing else differs. Hold the threshold as the only swept hyperparam."
- **Expected outcome** (kkanbu, verbatim): "the metric that should move is delta=0.16 OOD-tail success, concentrated at delta=0.08-0.16 where the flip-flop collisions live — I'd expect it to clear the >=5-point bar over OFF's 69% (target ~75-80%) and pull the weighted composite above 77.6, with NO movement (or a tiny dip) in-distribution at delta=0.04, because that's the coverage-vs-commitment control: if the gain were uniform across densities it would be smoothing, not commitment. The mechanism is that I'm stabilizing the exact sign-decision B1 showed OFF wins by and ON loses by — amplifying the committed geometry without competing for its gain."
- **Expected falsification** (kkanbu, verbatim — completed in iteration_2): "Hypothesis H about stream d09 is FALSIFIED if δ=0.16 OOD-tail success does not improve over the d09-B1 OFF arm's 69% by ≥5 points with the gain surviving the coverage-vs-commitment control — that is, the gain must persist under matched query-density coverage (the ON and OFF arms see the identical fixed-δ=0.04 on-policy query budget) so that the improvement is attributable to the invariance/commitment mechanism toggled ON rather than to the OOD-tail densities having been incidentally covered; if the ON arm beats 69% by ≥5 points but a coverage-matched OFF arm closes that same gap, the density-invariance claim is equally falsified because the movement traces to coverage, not to a genuinely density-invariant circuit."
- **Immutables self-check**: pass — all 8 §5 immutables respected, with positive evidence:
  1. Perception LIDAR-only: the hysteresis module reads the core's COMMANDED heading/lateral-velocity sign (a policy output), adds no new sensor channel — OK.
  2. Locomotion frozen: zero gradient anywhere; locomotion checkpoint read-only and untouched — OK.
  3. Environment fundamentals fixed: no physics/room/obstacle-generation change; module acts only on the policy's output command — OK.
  4. Evaluation pipeline fixed: the standard six-density sweep + fixed composite weighting is unchanged; the hysteresis is a property of the policy being evaluated, not an alteration of the sweep — OK.
  5. Training-data scale fixed: no training occurs (frozen OFF checkpoint reused); the ~10k-scale demos are untouched — OK.
  6. Core MLP (512,256,128) immutable: the module sits strictly DOWNSTREAM of the core output; no core parameter changes and no gradient enters the core — OK.
  7. Env = Go1NavigationForestEnvV5: unchanged — OK.
  8. No curriculum: test-time module, no training step at all; train δ=0.04 is trivially fixed (kkanbu's own note: "immutable #8 is trivially safe") — OK.
- **Anchor reference**: null (d08/d09 are anchorless by construction, program.md §12.6 / ADR 0009). A/B partner / bar is the d09-B1 OFF arm (composite 77.6, 69% @ δ=0.16), carried by the expected_falsification clause.
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal) + [iteration_2.md](iteration_2.md) (completed falsification clause)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d09-B1 `reopen_candidate: false`; no skipped prior-batch d09 cards) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | post-hoc commitment hysteresis (zero-gradient-into-core) | Layer a HyRL-style hysteretic deadband DOWNSTREAM of the frozen d09-B1 OFF core, committing the topological left/right-around-obstacle sign (single axis = deadband width/dwell) to recover the OOD-tail collisions B1 showed live in starved control gain | filled |
