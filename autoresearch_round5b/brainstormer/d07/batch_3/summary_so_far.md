# Summary So Far — Brainstormer, Stream `d07`, Batch 3

## 1. This stream-batch's websearch findings
(Source: autoresearch_round5b/websearches/d07/batch_3/report.md)
- The unlock is in the expert's velocity targets, not the BC loss. B2 proved the student
  faithfully copies the expert's repertoire and the A*/PIL-Control expert is yaw-only
  (vy≡0, flat vx, 0.75-capped vyaw). Breaking δ0.16 requires the *demonstrations* to
  contain strafe (vy≠0) and/or proximity-modulated brake (vx reduction). BC is
  support-bound → adding the primitive to data is necessary and (per quadruped-BC
  evidence, arXiv 2007.14290) plausibly sufficient.
- Cheapest §5-legal build = keep the A* global path, add a LOCAL REACTIVE layer emitting
  full (vx,vy,vyaw). Cheapest-first: APF (lateral repulsion + speed-reduction for free),
  then DWA, VO/ORCA single-agent core, TEB/MPC (heavier). Hybrid global+local is the
  standard nav stack and a standard IL expert (iter 4).
- Populate near-collision/evasive frames without curriculum or 10× data via DART noise
  injection (Laskey 2017, off-policy, no student-in-loop) — lower complexity than
  collision-recovery DAgger (iter 3-4).
- Two pre-registered risks (iter 3-5): (a) loco feasibility — verify the frozen
  Go1JoystickFlatTerrain loco tracks lateral vy; if not, fall back to proximity-modulated
  braking as the primary primitive (unambiguously trackable). (b) observability/
  covariate-shift — a holonomic reactive expert visits states the clean A* never did,
  with actions weakly cued by 64-beam LIDAR; budget for the student failing to imitate
  strafe even when demonstrated.

## 2. Project conventions for this stream (verbatim)
From program.md §5 ("What CAN be changed"):
> - Data — regenerate for new observation or expert variants when an experiment
>   explicitly requires it. Do not regenerate gratuitously.

From program.md §5 (immutable): "Training data scale: keep roughly the same order of
magnitude of demonstrations (10k-scale, not 10× more)." / "Training distribution is fixed
throughout training (no curriculum learning). The training-time obstacle density (δ=0.04)
... must not vary across training steps within a single run. Optimization-side schedules
(LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these
are not curriculum."

From program.md §12.4 (pil_control):
> - Action space: 3D velocity directly (Behavior Cloning on (75D_obs, 3D_vel) pairs)
> - Network: StudentPolicyNetwork (75D → core MLP → 3D output) in
>   src/navigation/networks/student_policy_network.py.
> - Demo dataset: data/imitation/forest/v5_clean.hdf5
> - Default training hyperparameters: 600k steps, batch 1024, learning rate 1e-3, cosine
>   schedule, 1000 warmup steps. Default k=1.

From program.md §12.6 (d06–d07): "combination / improvement of the paradigm streams ...
The brainstormer designs freely. ... batch-1 designs from paradigm priors; batches 2–4
fold in whatever sibling results have completed." Anchor policy: d06/d07 →
anchor_reference = list of 1–2 paradigm stream names; bar = max(referenced anchor means)
over non-provisional, non-abandoned references.

## 3. Within-stream prior cards (R5)
- d07-B1 — PIL-Control BC + density-perturbation LIDAR aug + same-scene consistency loss.
  FALSIFIED (composite 73.96 vs anchor 78.72; tail −6.67pp). Mechanism: the consistency
  loss bought density-invariance by desensitization — halved the LIDAR→command Jacobian
  and damped LIDAR→yaw most (0.45×), killing the expert's sole evasive primitive → 67%
  straight-in collisions. Verdict: invariance penalty is the wrong lever.
- d07-B2 — d08-B2 confirmed global-attention head + §5-legal near-obstacle BC reweighting,
  consistency loss dropped. FALSIFIED (composite ~69.94 lower bound; tail 57% < B1's
  59.33%). Mechanism: (1) perception capacity transfers cleanly (LIDAR→yaw Jacobian 28.4×
  near/far) — composite recovers to ~70 band, NOT a perception failure; (2) reweighting
  too weak to bite (1.2× near-frame over-representation); (3) decisively, the A* expert
  has no evasive primitives (vy≡0, flat vx, 0.75-capped vyaw) — reweighting just re-fits
  the same non-evasive yaw-only law. Gap opened: binding constraint is now isolated to the
  DEMONSTRATION DISTRIBUTION, not architecture or loss. Mandate: route batch-3 to the
  expert/data-generation track.
- Stream anchor: no state/anchors/d07.json (d07 is derived; it references pil_control).

## 4. Cross-stream R5 cards relevant to this stream
- d08-B2 (global self-attention LIDAR head): CONFIRMED authority-preserving perception
  (R=0.821 OOD retention; near/far yaw-Jac 28.4–292×). Already folded into d07-B2 as the
  perception head — keep it as the fixed, confirmed student architecture so the single new
  variable in B3 is the expert controller.

## 5. Reopen candidates in this stream
None. Both prior d07 cards are FALSIFIED-and-closed (loss-side + perception-side levers
explicitly exhausted); no card carries reopen_candidate: true.

## 6. What is UNKNOWN (the question B3 must resolve)
The single open question both prior cards converge on: does adding an evasive primitive
(lateral strafe and/or proactive braking) to the BC demonstrations break the δ0.16
collision ceiling under the SAME confirmed lidar_attention BC student? Sub-questions:
1. Which expert construction emits velocity-modulated strafe+brake evasion cheaply at the
   existing ~10k demo scale, while keeping everything else fixed? (APF local reactive
   layer on top of the existing A* global path is the cheapest §5-legal candidate.)
2. Loco feasibility: does the frozen Go1JoystickFlatTerrain loco actually track a commanded
   lateral vy? If not, strafe is un-imitable and braking must carry the hypothesis.
3. Observability / covariate shift: a holonomic reactive expert visits states the clean A*
   never did and emits actions only weakly cued by 64-beam LIDAR — can the LIDAR student
   imitate strafe at all even when it is demonstrated?
4. Code seam: the yaw-only repertoire is locked in
   src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py (line 223:
   safe_vy = base_velocity[1]  # Always 0 from pure pursuit; line 224 keeps turning to
   clear). This is exactly where an APF reactive layer injects vy (lateral repulsion) and
   vx braking, using the privileged obstacle state already extracted at collection time
   (forest_data_collector._extract_privileged_state). The student still sees LIDAR only.
