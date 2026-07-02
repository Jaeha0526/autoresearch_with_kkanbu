# Brainstormer Report — Stream `privileged_rl`, Batch 3

**Stream**: privileged_rl
**Batch**: 3
**Total iterations**: 2 (1 proposal turn + 1 neutral completion turn; response truncation, not a design change)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist — B2 is complete, reopen_candidate=false)

## Slot
- **Category**: privileged-clearance PBRS approach-speed prior (soft potential, single-axis c_d self-calibration).
- **Motivation** (verbatim): "a blunt closing-speed penalty (pure_rl-B2/d10) and a hard QP-style filter both fail because the frozen loco can't absorb the commanded decel, and the giveback hides in falls, not collisions. B2 then proved the deeper thing: a contact-horizon gate is structurally inert because 84-86% of collisions are already kinematically committed at the 0.30m gate-entry, past the ~0.473m point-of-no-return. So the ONLY quantity left to move is speed-at-contact, and the only place to move it is UPSTREAM, before commitment. The PBRS form is exactly the shape I want because Ng-1999 policy-invariance means it CANNOT buy d0.16 by globally over-braking -- that structurally defuses both the low-density regression and the collisions->falls giveback."
- **Concrete config** (verbatim): Add a single potential-based shaping term `F = gamma*Phi(s') - Phi(s)`, gamma pinned at training gamma=0.99515. `Phi(s) = -w * relu(v_fwd(s) - v_max(clearance(s)))^2` — the potential penalizes ONLY the excess of forward speed over the cap `v_max(clearance) = sqrt(2*c_d*(clearance - margin))`, zero when already under the cap (soft prior, not a global brake).
  - **Privileged channel (explicit)**: clearance enters the shaping potential directly, computed from the **privileged_state** (nearest-k=3 signed clearance — the same signal B1's asymmetric critic consumes). NOT from the actor's LIDAR (that's d06-B3's territory), and NOT routed through the critic value-advantage (proven inert in B2 at ~0.014 m/s). Retain B1's asymmetric clearance-critic.
  - **Approach-horizon gate**: apply the potential only in the approach band, clearance in **[1.0, 1.5] m**, operationalized on **projected-TTC along the current heading** (forward-arc range / forward speed), NOT raw omnidirectional range — fires on the obstacle being closed on, before the ~0.47 m point-of-no-return, so the robot ENTERS slower.
  - **Swept axis (single)**: `c_d in {0.5, 0.8, 1.64}`. Everything else frozen.
  - **Frozen at B1 restore recipe**: lr=5.0009e-4, entropy=0.011218, unroll=25, gamma=0.99515, gae_lambda=0.95418, margin fixed, w fixed, 5e8 steps. Retain asymmetric clearance-critic.
  - **Restore**: continuation from the 014959-family / B0 ckpt `000125798400` (as B1/B2 used).
  - **Staging**: 1+2 seed protocol — single-seed sweep over c_d first, promote the best to 3 seeds.
- **Decel-budget resolution (verbatim)**: "Sweep c_d, do NOT pin it. The websearch's c_d~1.64 and the empirically measured sustained decel ~0.5-0.8 (median strong-brake 0.42) disagree by more than 2x, and a wrong c_d is catastrophic in exactly one direction -- too high a c_d lets the robot enter too fast to actually stop, silently converting the whole mechanism into another inert term... Making c_d the swept axis lets the sweep self-calibrate the true-but-uncertain decel; c_d=1.64 becomes the falsifiable literature point, and 0.5/0.8 bracket the measured budget. Since pure_rl-B3 is separately nailing true c_d with a stopping-test, this sweep also cross-validates that number rather than depending on it." → **RESOLVED: c_d is THE SWEPT AXIS (self-calibrating), not pinned.**
- **Expected outcome** (verbatim): "d0.16 should rise by ~+4 to +6pp against the 85.83-ish paradigm level [from B1's 72.67 toward ~77-80], driven by lower speed-at-contact converting would-be point-blank collisions into clean passes... most likely c_d in {0.5, 0.8}, with c_d=1.64 predicted to be near-inert (enters too fast) as the internal negative control. Composite should rise modestly (~+0.5-1.0 over B1's 86.65) if and only if that lift is genuine and not a window-slide. Low-density bands d0.01–0.08 should stay flat by construction (PBRS invariance + the relu-gate giving zero shaping whenever the closing-into-cone signal is inactive)... For d0.12 my expectation is a wash -- flat."
- **Expected falsification** (verbatim): "Hypothesis H (that a cone-gated, decel-capped inverse-TTC braking-commitment term induces a genuine density-invariant lift in the OOD tail rather than another window-slide or an over-braking Pareto trade) about stream `privileged_rl` is FALSIFIED if metric M = per-density success does not move such that ALL FOUR of the following hold simultaneously: (1) d0.16 success rises >= +4pp versus the anchor AND the mechanism is lower measured speed-at-contact (not a global slowdown); (2) NO d0.12 giveback -- d0.12 does not fall more than ~1pp below anchor; (3) NO regression at the low-density bands d0.01–0.08 (each stays within ~1pp of anchor, the mirror-image/over-braking guard); and (4) NO collisions-converted-to-falls -- the d0.16 fall-rate does not rise above the anchor's fall-rate (the explicit fall-rate guard). If any one of these four fails, the hypothesis is falsified."
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR only: actor stays LIDAR+state; the privileged clearance is a TRAINING-time reward/critic-side signal from privileged_state (as B1 already uses), not added to actor perception — OK. (2) Loco frozen: reward-shaping term only, no gradients into the loco checkpoint — OK. (3) Env fundamentals: physics/room/obstacle-gen unchanged — OK. (4) Eval pipeline: standard six-density sweep, only target density varies — OK. (5) Training-data scale: RL, no demo scale-up — OK/N/A. (6) Core MLP (512,256,128): no architectural change; the asymmetric clearance-critic is an auxiliary module — OK. (7) Env V5: restore-continuation from the B0 V5 checkpoint — OK. (8) No curriculum: the shaping term has fixed c_d/margin/w within a run and training density is fixed at δ=0.04; c_d is swept ACROSS runs (a hyperparameter sweep), not scheduled within a run — OK.
- **Anchor reference**: `null` (paradigm-stream convention per ADR 0009; B0/B1/B2 all null; kkanbu confirmed null for B3, holding itself to the ~85.83 paradigm level as the numeric bar but recording the field as null).
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal) + [iteration_2.md](iteration_2.md) (completion of expected outcome + falsification + anchor_reference).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | privileged-clearance PBRS approach-speed prior | Soft PBRS potential Phi=-w·relu(v_fwd − sqrt(2·c_d·(clearance−margin)))^2 on privileged_state clearance, gated at the 1.0–1.5 m approach horizon by projected-TTC; sweep c_d∈{0.5,0.8,1.64} (self-calibrating the true decel); restore-continue from B0 ckpt, retain B1 critic; 4-part falsifier incl. fall guard | filled |
