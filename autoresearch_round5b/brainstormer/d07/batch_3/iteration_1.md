# Iteration 1 — Stream `d07`, Batch 3

## Design context considered
- summary_so_far §6 UNKNOWNs: does adding an evasive primitive (strafe/brake) to the demos
  break the δ0.16 collision ceiling under the SAME confirmed lidar_attention BC student?
  Loco-feasibility risk (vy trackable?) and observability/covariate-shift risk.
- §12.4 pil_control conventions (StudentPolicyNetwork, v5_clean.hdf5, BC on (obs,3D-vel)).
- §5 immutables (perception LIDAR-only, frozen loco, env fundamentals, fixed six-density
  eval, fixed ~10k data scale, core MLP (512,256,128), V5 env, no curriculum) AND the
  §5 CAN-change clause that explicitly permits regenerating data for "expert variants when
  an experiment explicitly requires it."
- Prior d07 mechanism findings (B1/B2 parts 6/7): loss-side and perception-side BC levers
  exhausted; binding constraint isolated to the demonstration distribution (yaw-only
  expert: vy≡0, flat vx, 0.75-capped vyaw). d08-B2 confirmed global-attention head present.
- Anchor inventory: pil_control anchor = composite 78.72 (single_seed, provisional=FALSE →
  numerically usable), tail δ0.12=70% / δ0.16=62%. No referenced stream is abandoned or
  provisional → anchor_reference=['pil_control'] is valid; bar = 78.72.

## Proposal reasoning
Why this category (expert/data-generation track, NOT another BC-loss lever): both prior
d07 cards independently pin the binding constraint to the demonstration support, not the
loss or the perception head. B1 showed loss-side invariance penalties actively desensitize
the one evasive channel; B2 showed that even with the confirmed authority-preserving
attention head AND a near-obstacle reweighting incentive, the tail does not recover because
the expert target is yaw-only. BC is support-bound: the student cannot emit a primitive the
expert never demonstrates. Therefore the ONLY untested, mechanism-grounded lever left is to
put an evasive primitive into the demonstrations themselves. This is the explicit batch-3
mandate from d07-B2 part 7 and the websearcher's actionable signal.

Why APF specifically (alternatives weighed): the demos already use an A* GLOBAL path; the
cheapest §5-legal change is to keep that global path and add a LOCAL REACTIVE layer at the
existing trajectory→velocity conversion seam (trajectory_to_velocity_wrapper.py:223, where
safe_vy is hard-zeroed). APF gives both required primitives for free from one potential
field: a lateral repulsion gradient → vy (strafe away from the nearest obstacle), and a
longitudinal speed-reduction term → vx braking as clearance shrinks. DWA (velocity-space
search), VO/ORCA (single-agent holonomic core), and TEB/MPC all also produce strafe+brake
but are heavier to implement and tune for no mechanism advantage at this test's resolution —
they would add scope without sharpening the single-variable test. So APF is cheapest-first.
DART noise injection into the expert during collection is included as a low-cost off-policy
add-on to populate near-collision/recovery frames (it is action-side perturbation at fixed
δ=0.04, NOT a density curriculum) — but kept optional/secondary so it does not muddy the
single-variable attribution; if included it is part of the "new expert" variable.

Why hold everything else fixed: to make the expert controller the SINGLE new variable. Same
confirmed lidar_attention student architecture (d08-B2 global-attention head on the
PIL-Control BC base), no consistency loss, plain BC objective (drop B2's reweighting so the
only delta vs the no-reweight d08-B2/d07-B2 sibling is the data), same ~10k demo scale, same
δ=0.04 collection/training density, same 75D/k=1 obs slicing, same six-density eval. The
attribution control is the same student trained on the OLD yaw-only v5_clean.hdf5.

Risk handling (pre-registered): (a) loco feasibility — verify the frozen
Go1JoystickFlatTerrain loco actually tracks commanded lateral vy before committing to
strafe; if it cannot strafe, fall back to a BRAKE-ONLY APF expert (proximity-modulated vx
reduction only, vy left 0), which is unambiguously trackable and still injects a genuinely
new evasive primitive. (b) observability/covariate-shift — a holonomic reactive expert
visits states the clean A* never did, and lateral evasion is only weakly cued by 64-beam
LIDAR; the student may fail to imitate strafe even when demonstrated. Hence brake-only is
framed as the safe fallback hypothesis and the win is stated as a TAIL lift, not a full
recovery guarantee.

## Proposal
- Category: cross-paradigm hybrid — expert/data-generation track: APF strafe+brake local
  reactive layer on the A* global expert, re-trained on the confirmed lidar_attention BC
  student (PIL-Control base). Drop B1's consistency loss and B2's reweighting.
- Motivation: B1/B2 isolated d07's binding constraint to the demonstration distribution: a
  yaw-only A* expert (vy≡0, flat vx, 0.75-capped vyaw) gives the BC student no brake/strafe
  to imitate, so the δ0.16 collision ceiling cannot be broken by any loss/perception lever.
  Adding an evasive primitive to the demos is the necessary (and, per quadruped-BC evidence,
  plausibly sufficient) move.
- Concrete config:
  - Expert: KEEP the A* global path; add an APF LOCAL REACTIVE layer at the trajectory→
    velocity conversion seam (src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py,
    where safe_vy is currently hard-zeroed). Lateral repulsion gradient → vy strafe;
    longitudinal speed-reduction → vx braking, both driven by proximity from the privileged
    obstacle state already available at collection time (forest_data_collector
    ._extract_privileged_state). Cap |vy| and the brake so commands stay within the loco's
    trackable joystick-velocity envelope. Optional DART action-noise during collection to
    populate near-collision/recovery frames (fixed δ=0.04, off-policy — not a curriculum).
  - Data: regenerate forest demos at the SAME ~10k scale / fixed δ=0.04 in V5 (NOT 10×);
    slice to k=1 / 69D from the canonical bundle per §12.4.
  - Student: SAME confirmed lidar_attention global-attention head + StudentPolicyNetwork
    core MLP (512,256,128), plain BC loss (no consistency loss, no reweighting). Same
    training hparams band as pil_control (batch 1024, lr 1e-3 cosine, warmup).
  - Eval: standard six-density sweep, fixed composite weighting.
  - Attribution control: same student trained on the OLD yaw-only v5_clean.hdf5.
  - Fallback (loco-gated): if loco cannot track vy, run BRAKE-ONLY APF (vx reduction only).
- Expected outcome: vs the pil_control anchor (composite 78.72; δ0.12=70%, δ0.16=62%),
  the strafe+brake student lifts the OOD tail (δ0.12+δ0.16 combined success) by ≥ +4 pp and
  reduces high-density (δ0.12/0.16) collision rate, because the student now has a brake/
  strafe maneuver to thread or open the closing gaps that previously caused late
  (path-frac ~0.95) collisions. Brake-only is the lower-ceiling safe variant.
- Expected falsification: Hypothesis H_d07-B3 (adding an evasive strafe+brake primitive to
  the BC demonstrations breaks the δ0.16 collision ceiling) is FALSIFIED if, vs the
  pil_control anchor (78.72; δ0.12=70%/δ0.16=62%), the new student's OOD-tail (δ0.12+δ0.16)
  success does not rise by ≥ +4 pp AND high-density collision rate does not fall — in
  particular if closed-loop probes show the student still runs a yaw-only law (|vy|≈0,
  vx clutter-invariant), i.e. it failed to imitate the demonstrated evasive primitive
  (observability ceiling) rather than the primitive being absent from the data.
- Anchor reference: ['pil_control'] (non-provisional, non-abandoned; bar = 78.72).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none open)
- Immutables self-check: pass (see below)

## §5 immutables self-check (positive evidence, all 8)
1. Perception LIDAR only: the APF expert reads ground-truth obstacle geometry ONLY at
   data-generation time (a privileged expert is explicitly legal); the deployed STUDENT's
   observation stays LIDAR-only (base + 64-beam + k=1 history) — OK.
2. Locomotion frozen: the expert emits (vx,vy,vyaw) velocity commands through the SAME
   frozen Go1JoystickFlatTerrain loco; no fine-tuning, no gradients into loco. The loco
   feasibility check only READS its tracking behavior — OK.
3. Environment fundamentals fixed: demos are collected in the same V5 env with unchanged
   physics, 30×30 m room, and obstacle-generation logic; only the expert CONTROLLER changes
   — OK.
4. Evaluation pipeline fixed: unchanged six-density sweep with the fixed composite weighting;
   only target density varies — OK.
5. Training-data scale fixed: demos regenerated at the SAME ~10k scale (matching v5_clean
   episode/frame count), explicitly NOT 10× — OK.
6. Core MLP (512,256,128) immutable: StudentPolicyNetwork core unchanged; the
   global-attention head is an auxiliary module around the core — OK.
7. Env = Go1NavigationForestEnvV5: collection and eval both in V5; V3 not used — OK.
8. No curriculum: demos collected and student trained at FIXED δ=0.04; the APF expert is
   reactive within a scene but obstacle density / room size / goal distribution do not vary
   across training steps. DART action-noise is an off-policy perturbation of expert ACTIONS
   at fixed δ, not a density/difficulty schedule — OK.
All 8 clear → finalize.
