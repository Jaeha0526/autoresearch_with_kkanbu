# Iteration 1 — Stream `privileged_rl`, Batch 3

## Prompt to kkanbu
[Full summary_so_far quoted verbatim + the program.md §5 immutables block (8 items) + the tailored privileged_rl question + the decel-budget reconciliation ask. See summary_so_far.md for the context body; the immutables block sent verbatim was:]

> === IMMUTABLES (program.md §5) -- your proposal MUST respect these; do NOT design an experiment that varies any of them ===
> 1. Perception: LIDAR only -- no depth, camera, or RGB features.
> 2. Locomotion frozen -- the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed -- physics, the 30x30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed -- the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed -- ~10k-scale demos; no 10x scale-up.
> 6. Core MLP (512, 256, 128) immutable -- auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 -- not V3, not a new variant.
> 8. No curriculum -- training-time obstacle density (d=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

Question: propose ONE experiment revisiting privileged RL (the SOFT PBRS approach-speed prior), returning category / motivation / concrete config (exact Phi form, single swept axis + grid, explicit privileged-clearance channel, approach-horizon gate, what is frozen, restore ckpt) / expected outcome / expected_falsification (4-part incl. fall guard). ALSO resolve the decel-budget question (swept c_d vs pinned c_d + swept gamma).

## kkanbu response (verbatim)
**category**: privileged-clearance PBRS approach-speed prior (soft potential, single-axis c_d self-calibration).

**motivation**: My prior batches taught me the same lesson twice -- a blunt closing-speed penalty (pure_rl-B2/d10) and a hard QP-style filter both fail because the frozen loco can't absorb the commanded decel, and the giveback hides in falls, not collisions. B2 then proved the deeper thing: a contact-horizon gate is structurally inert because 84-86% of collisions are already kinematically committed at the 0.30m gate-entry, past the ~0.473m point-of-no-return. So the ONLY quantity left to move is speed-at-contact, and the only place to move it is UPSTREAM, before commitment. The PBRS form is exactly the shape I want because Ng-1999 policy-invariance means it CANNOT buy d0.16 by globally over-braking -- that structurally defuses both the low-density regression and the collisions->falls giveback, which is the whole reason I trust it over anything I've tried before.

**concrete config**: Add a single potential-based shaping term F = gamma*Phi(s') - Phi(s), gamma pinned at the training gamma=0.99515. Phi(s) = -w * relu(v_fwd(s) - v_max(clearance(s)))^2, i.e. the potential penalizes only the EXCESS of forward speed over the physically-grounded cap v_max(clearance) = sqrt(2*c_d*(clearance - margin)), zero when the robot is already under the cap (so it's a soft prior, not a global brake). PRIVILEGED CHANNEL: clearance enters through the privileged shaping potential directly -- clearance is computed from the privileged_state (nearest-k=3 signed clearance, same signal B1's asymmetric critic already consumes), NOT from the actor's LIDAR (that's d06-B3's territory) and NOT routed through the critic value-advantage (proven inert in B2 at ~0.014 m/s). This keeps it an EXPLICIT reward channel. Retain B1's asymmetric clearance-critic. GATE: apply the potential only in the approach band, clearance in [1.0, 1.5]m, operationalized on projected-TTC along the current heading (forward-arc range divided by forward speed) rather than raw omnidirectional range -- I want the prior to fire on the obstacle I'm actually closing on, before the ~0.47m point-of-no-return, so the robot ENTERS slower. SWEPT AXIS: c_d in {0.5, 0.8, 1.64}, everything else frozen. FROZEN at B1 restore recipe: lr=5.0009e-4, entropy=0.011218, unroll=25, gamma=0.99515, gae_lambda=0.95418, margin fixed, w fixed, 5e8 steps. RESTORE: continuation from the 014959-family / B0 ckpt 000125798400 as B1/B2 used.

**DECEL-BUDGET RESOLUTION**: Sweep c_d, do NOT pin it. The websearch's c_d~1.64 and the empirically measured sustained decel ~0.5-0.8 (median strong-brake 0.42) disagree by more than 2x, and a wrong c_d is catastrophic in exactly one direction -- too high a c_d lets the robot enter too fast to actually stop, silently converting the whole mechanism into another inert term. I refuse to hang the result on an assumed decel I have reason to believe is wrong. Making c_d the swept axis lets the sweep self-calibrate the true-but-uncertain decel; c_d=1.64 becomes the falsifiable literature point, and 0.5/0.8 bracket the measured budget. Since pure_rl-B3 is separately nailing true c_d with a stopping-test, this sweep also cross-validates that number rather than depending on it. That's the honest design -- the answer shouldn't be a hostage to a coefficient I haven't verified.

**expected outcome**: I expect d0.16 to move from B1's 72.67 by >=+4pp (target ~77-80) at the c_d that actually matches the loco's absorbable budget -- most likely c_d in {0.5, 0.8}, with c_d=1.64 predicted to be near-inert (enters too fast) as the internal negative control. The mechanism: the prior lowers speed-at-contact BY ENTERING SLOWER, the one lever B2 proved a contact gate can't touch. Composite should rise modestly (~+0.5-1.0 over B1's 86.65) if and only if that lift is genuine and not a window-slide. Low-density bands 0.01-0.08 should stay flat by construction (PBRS invariance + the relu-[continued in iteration_2]).

## Status
- Slot covered: partial (response truncated at expected outcome; falsification + anchor_reference pending)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
