# summary_so_far — Stream `d07`, Batch 2

d07 is a **HYBRID** stream (program.md §4.2 / §12.6): it designs by *combining
completed sibling results*. `anchor_reference = ['pil_control']` (anchor composite
**78.72**, weighted, per `experiment_cards/d07/batch_1/B1.json`). Any claim within
the anchor's tight CI is within seed noise, not a meaningful improvement.

## Current state relevant to this stream

**d07-B1 was robustly FALSIFIED** (`experiment_cards/d07/batch_1/B1.json`, parts
5-7). Recipe = PIL-Control velocity BC + density-perturbation LIDAR augmentation +
a same-scene L2 consistency loss on penultimate features (lambda=0.5). Result:
3-seed composite **73.96 +/- 0.58** = **-4.76 pp** below the pil_control anchor
(78.72); tight CI [73.39, 74.56] -> the shortfall is deterministic, not seed noise.
The OOD tail (delta=0.12/0.16) *fell* -6.67 pp vs the predicted +6-10 pp lift.

**Dominant failure mechanism** (card parts 6-7, 3-turn mechanism analysis):
- The consistency loss achieved density-invariance by **DESENSITIZATION, not
  competence** -- it ~halved the LIDAR->command Jacobian and damped the **LIDAR->yaw
  channel most** (0.45x). Yaw steering is the A*-expert's *sole* evasive primitive.
- Behavioral expression: 67% straight-in, no-brake, faster-than-baseline
  collisions (43.7% collision @ delta=0.16). Same "consistency-as-LIDAR-denoiser"
  harm the d09 mechanism found.
- **Shared BC CEILING** (established across d07/d09/d11): the A*-expert demos have
  NO evasive repertoire -- `vy == 0.000` (never strafes), `vx` clutter-invariant
  (corr(closest-beam, vx)=+0.025, never brakes). Its *only* clutter response is to
  turn more (vyaw_var 0.133 nearest vs 0.084 farthest). BC can only clone a
  non-evasive, yaw-only policy.

**Card part-7 batch-2 direction**: TRANSFER d08-B2's CONFIRMED global self-attention
LIDAR head onto the PIL-Control base, DROP the harmful consistency loss. d08-B2
(`experiment_cards/d08/batch_2/B2.json`, complete) is the round's one confirmed
OOD-retention win: high-density retention ratio **R = 0.821** (vs set-pool B1
0.611), 3 seeds clearing. BUT d08-B2's own mechanism analysis shows the win is
**angular-resolution-preserved, proximity-scaled YAW steering** off the unpooled
64-beam profile -- `vx` stays pinned ~0.75 in *every* seed (no speed-caution).
So the attention head improves OOD *retention* but is itself **ceiling-bounded** by
the same missing brake/strafe -- it can match but not strictly beat the anchor.

## Relevant prior websearch (batch 1)

`websearches/d07/batch_1/report.md`: surfaced density-augmentation +
consistency-loss DG precedents (DDFE arXiv:2312.12098, SelfReg arXiv:2104.09841)
that motivated B1 -- now known to be the *wrong* lever (the invariance penalty
removes the tail signal). Also noted permutation-invariant/attention LIDAR heads as
auxiliary modules (§12.8) and that the OOD tail is the only regime the composite
rewards. The reusable carry-over: tail-lift is the only thing that counts; in-dist
cells are saturated.

## Known open questions (the batch-2 research gap)

The hybrid for batch 2 should COMBINE d08's confirmed attention perception with a
**COMPLEMENTARY, §5-legal lever** that attacks the BC collision-geometry ceiling --
under a **FIXED dataset** (NO demo re-collection; brake/strafe-expert re-collection
is FORBIDDEN by §5; canonical V5 demos only; core MLP (512,256,128) immutable; BC
velocity student; train delta=0.04; eval immutable).

1. Does **near-obstacle sample REWEIGHTING / Balanced-BC / DR-BC** -- upweighting the
   rare near-obstacle frames the expert *does* have -- recover more evasive behavior
   from a mostly-non-evasive expert under a fixed dataset?
2. Can fixed-dataset loss reshaping (focal/hard-example mining for continuous-action
   regression, critical-state weighting) **amplify a rare-but-PRESENT behavior** (the
   expert's clutter-conditioned yaw steering) -- vs the hard support limit that BC
   cannot manufacture an *absent* action (brake/strafe)?
3. How does an attention/global-perception head **interact** with such reweighting --
   compound, conflict, or redundant?
4. **The honest ceiling**: if the expert truly never brakes/strafes, can any
   §5-legal lever move the *absolute* composite above 78.72, or is d07 structurally
   anchor-bounded? (BC support-coverage / out-of-support extrapolation limit.)
