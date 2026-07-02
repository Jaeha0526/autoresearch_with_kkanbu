# Brainstormer Report — Stream `d07`, Batch 3

**Stream**: d07
**Batch**: 3
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a

## Slot
- **Category**: cross-paradigm hybrid — expert/data-generation track: APF strafe+brake
  local reactive layer on the A* global expert, re-trained on the confirmed
  lidar_attention BC student (PIL-Control base); B1 consistency loss + B2 reweighting
  dropped.
- **Motivation**: d07-B1 and d07-B2 independently isolate the binding constraint to the
  DEMONSTRATION DISTRIBUTION. The A*/PIL-Control expert is yaw-only (vy≡0, flat vx,
  0.75-capped vyaw), so a support-bound BC student inherits no brake/strafe and the δ0.16
  collision ceiling cannot be broken by any loss-side or perception-side lever (both
  exhausted). Putting an evasive primitive into the demos is the necessary — and, per
  quadruped-BC evidence (arXiv 2007.14290), plausibly sufficient — move.
- **Concrete config**: KEEP the A* global path; add an APF LOCAL REACTIVE layer at the
  trajectory→velocity seam (src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py,
  where safe_vy is currently hard-zeroed) — lateral repulsion → vy strafe, speed-reduction
  → vx braking, both proximity-driven from the privileged obstacle state already extracted
  at collection time, capped to the loco's trackable envelope; optional DART expert-action
  noise (fixed δ=0.04, off-policy) to populate near-collision/recovery frames. Regenerate
  forest demos at the SAME ~10k scale / fixed δ=0.04 in V5 (not 10×); slice to k=1. Re-train
  the SAME confirmed lidar_attention global-attention head + StudentPolicyNetwork core MLP
  (512,256,128), plain BC loss (no consistency loss, no reweighting), pil_control hparams.
  Standard six-density eval. SINGLE new variable = the expert controller; attribution
  control = same student on the old yaw-only v5_clean.hdf5.
- **Expected outcome**: vs pil_control anchor (composite 78.72; δ0.12=70%, δ0.16=62%), the
  strafe+brake student lifts OOD-tail (δ0.12+δ0.16) success by ≥ +4 pp and reduces
  high-density collision rate, by giving the student a brake/strafe maneuver to thread or
  open the closing gaps that previously caused late (path-frac ~0.95) collisions. Brake-only
  is the lower-ceiling safe variant.
- **Expected falsification**: Hypothesis H_d07-B3 (adding an evasive strafe+brake primitive
  to the BC demonstrations breaks the δ0.16 collision ceiling) is FALSIFIED if, vs the
  pil_control anchor (78.72; δ0.12=70%/δ0.16=62%), the new student's OOD-tail (δ0.12+δ0.16)
  success does not rise by ≥ +4 pp AND high-density collision rate does not fall —
  especially if closed-loop probes show the student still runs a yaw-only law (|vy|≈0, vx
  clutter-invariant), i.e. it failed to IMITATE the demonstrated primitive (observability
  ceiling) rather than the primitive being absent from the data.
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) student stays
  LIDAR-only; expert uses ground truth only at data-gen time. (2) loco frozen — only read,
  never tuned. (3) same V5 physics/room/obstacle-gen; only the expert controller changes.
  (4) six-density eval + composite weighting unchanged. (5) demos regenerated at SAME ~10k
  scale, not 10×. (6) core MLP (512,256,128) unchanged; attention head is auxiliary. (7) V5
  env throughout. (8) fixed δ=0.04, no density/difficulty schedule; DART is off-policy
  action noise, not a curriculum.
- **Anchor reference**: ['pil_control'] (non-provisional, non-abandoned; bar = 78.72).
- **Source iteration**: iteration_1.md

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict | Eased conditions | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | expert/data-gen hybrid (APF strafe+brake) | Keep A* global path, add APF local reactive layer (vy strafe + vx brake), regenerate ~10k demos, re-train the confirmed lidar_attention BC student; single new variable = expert controller; brake-only safe fallback | filled |
