# Iteration 1 — Stream `d06`, Batch 2

## Design context considered
- **summary_so_far §6 unknowns:** (1) can a fixed velocity-coupled braking reward recover
  the mid-band WITHOUT eroding the +8pp δ=0.16 perception win; (2) calibration/sign — LIGHT
  enough to not over-conservatize; (3) composition with the PointNet head; (4) checkpoint
  selection as a free fix for seed_1.
- **Mechanism truth from d06-B1 (parts 6-7):** the δ=0.16 win (72%, robust 70/73/73) is a
  PERCEPTION effect (PointNet density-invariant set-encoder), NOT control → MUST be preserved.
  The mid-band loss (δ=0.12 −8) is a CONTROL deficit: d06 is "fast, no-brake"
  (speed ~1.49, timeout≈0, collision-dominated at every density). seed_1 outlier = eval'd the
  FINAL over-trained checkpoint.
- **Cross-stream complement (privileged_rl-B1):** the SAME δ=0.16 ceiling is reached "slow,
  braked" (collision 18% vs d06 25.3%) via a collision→timeout caution dial. d06 lacks exactly
  this brake. CF in privRL-B1 part 7: recovering the mid-band → ~89.5 composite.
- **Immutables (§5):** reward shaping (RL only) is FREE; reward *weights* must be constant
  across training steps (no curriculum); LIDAR-only perception; core MLP (512,256,128) immutable;
  env V5; eval pipeline fixed; train δ=0.04.
- **Anchor inventory (d06 is a HYBRID stream, ADR 0009 → list of 1-2 paradigm names):**
  `state/anchors/privileged_rl.json` = **85.83**, `provisional: false`, `single_seed: true`,
  checkpoint `…000506880000` (FINAL, ~506.88M; not best-by-reward, but no late degradation
  because B0 was warm-started). d06-B1's lineage anchor was `["privileged_rl"]`. No referenced
  stream is abandoned or provisional → valid. Bar = max(referenced means) = **85.83**.

## Proposal reasoning
**Why this category (cross-paradigm hybrid — import privRL's braking into d06's perception
policy via a §5-legal reward term).** d06-B1 already proved the perception half: PointNet
gives the +8pp@0.16. The only thing standing between 85.33 and a champion-clearing score is
the brake-less control law that loses the mid-band to collisions. privileged_rl-B1 is an
existence proof that adding a braking/caution dial converts those very collisions into
recoverable outcomes at the SAME ceiling — so the highest-information, lowest-risk batch-2
move is to give d06's confirmed-good perception policy the one thing it lacks: braking in
clutter. This is a genuine cross-stream combination (the d06/d07 directive), not a new paradigm.

**Why a velocity-coupled clearance penalty (and the exact form).** §5 forbids architecture
changes to the core MLP and curriculum; reward shaping is explicitly free. The WS converged on
a **velocity-dependent collision/proximity penalty** as the field-supported, curriculum-free
way to induce braking. I operationalize it as a per-step penalty that fires only inside a tight
clearance margin and scales with forward speed:

    r_brake = - w_brake * v_planar * max(0, 1 - d_clear / d_margin)

where `d_clear` = ground-truth signed surface clearance to the nearest obstacle
(`dist - obstacle_radius(0.3) - robot_radius(0.3)`, the SAME geometry privileged_rl-B1 already
computes env-side from `info['obstacle_positions']`), `v_planar` = forward planar speed
magnitude, `d_margin` = 0.5 m (fixed), `w_brake` = 2.0 (fixed). The factor
`max(0, 1 - d_clear/d_margin)` is 0 beyond 0.5 m clearance and ramps to 1 at contact, so the
penalty is **active only in genuine clutter** and **zero in the open** → it cannot touch the
saturated δ≤0.04 cells where the robot is rarely within 0.5 m of an obstacle.

**Sign check (the WS's decisive point):** the term is NEGATIVE and grows with speed AND
proximity → it penalizes *speed-into-clutter* → the policy's reward-maximizing response is to
SLOW when near obstacles. This is the inverse of the Frontiers speed-reward template the WS
flagged. Correct sign.

**Using ground-truth clearance is NOT a perception violation.** The reward is a training signal
computed env-side; the actor still observes LIDAR only. This is exactly the privilege
privileged_rl-B1 used for its critic descriptor — §5 immutable #1 governs the actor's
*observations*, not the reward function.

**Calibration to avoid the WS's central risk (over-conservatism erodes OOD).** I keep it LIGHT
on two axes: (a) **tight margin** 0.5 m — bites only just outside the collision boundary, not
across open space, structurally protecting δ=0.16's full-speed reactive survival; (b)
**modest weight** w_brake=2.0 — at worst case (v≈1.5, contact) it contributes ≈ −3.0/step,
meaningful against `velocity_smoothness=-1` and `collision=-10` but far below `goal_progress=50`
/ `goal_reached=250`, so it reshapes the speed-in-clutter gradient without dominating the goal
drive. This is a small velocity-coupled term, not a flat collision-weight bump. **Single fixed
value, no sweep** — a sweep would be multiple configs (a d10/d11 tuning pattern, not a hybrid
slot); I pick one principled calibration and let the 1+2 seed protocol test it.

**Alternatives weighed and rejected:**
- *Velocity-scaled terminal collision penalty* (`-10·(1+κ|v|)` only on collision): safest
  re over-conservatism (fires only on contact) but a sparse signal — weaker braking gradient,
  slower to learn. Rejected as headline; the tight-margin continuous form already bounds the
  over-conservatism risk while giving a denser, more learnable brake-in-clutter gradient.
- *Bumping the flat `collision` weight* (−10 → −20): exactly the "over-large/flat bump" the WS
  warns erodes OOD and over-conservatizes the densest cell. Rejected — would threaten the +8pp.
- *velocity_smoothness penalty increase* (§12.1 knob): damps jerk but is density-blind — it
  would slow the robot EVERYWHERE including the open cells and the δ=0.16 reactive regime, not
  selectively in clutter. Rejected (d06-B1 part 7 lever (3), lower priority).
- *Re-importing privRL's enriched critic into d06*: that is privileged_rl-B1's route and would
  confound two big mutations; the reward route is the cleaner single-variable test of "does
  braking recover d06's mid-band."

**The free checkpoint add-on — folded in, clearly subordinate.** d06-B1's seed_1 outlier was a
checkpoint-selection loss. The new run gets the same insurance for free: select the eval
checkpoint by **best brax-logged TRAINING reward** (at δ=0.04), applied uniformly to all 3 seeds.
I deliberately use train-reward (NOT the 6-density eval composite) to avoid test-set leakage —
selecting by the eval composite would inflate the score and break anchor comparability.
**Comparability note:** the privileged_rl anchor used its FINAL checkpoint (`…000506880000`)
but had no late degradation (warm-started, stable); d06 from-scratch over-trains, so best-by-
train-reward is a legitimate early-stop, not an unfair advantage. To preserve attribution, the
analyzer should also report the final-checkpoint composite as a reference. This add-on is
orthogonal to the reward term (it touches neither reward nor architecture) and is NOT the
scientific variable — the braking term is. I fold it in because it is zero extra compute and
removes the seed_1 over-training noise that would otherwise confound the braking-term readout.

**Why this is the most useful slot given the task.** It targets the one quantified gap between
d06 and a champion (the mid-band, worth ~+3 composite per the privRL-B1 CF), preserves the
confirmed positive (δ=0.16 perception win), respects every immutable, and is a clean
single-scientific-variable test with a free orthogonal hygiene fix.

## Proposal
- **Category:** cross-paradigm hybrid — keep d06's privileged-AC + density-invariant PointNet
  LIDAR set-encoder; ADD a LIGHT, §5-legal, curriculum-free **velocity-coupled clearance
  (braking) reward term** importing privileged_rl-B1's collision→caution dial via reward.
  Free orthogonal add-on: best-by-train-reward checkpoint selection.
- **Motivation:** d06-B1's +8pp δ=0.16 win is a PERCEPTION effect to preserve; its mid-band
  loss is a brake-less CONTROL deficit. privileged_rl-B1 proves a braking dial recovers exactly
  those collisions at the same ceiling (CF → ~89.5). Give d06 the brake via reward.
- **Concrete config:** Base = the d06-B1 recipe verbatim (`configs/Go1NavigationForestEnvV5/d06/`,
  PointNet privileged actor, MLP privileged critic unchanged, `action_history_len=1`/69D,
  `RESTORE=None` from-scratch, rl_config lr 1e-3 / entropy 7e-5, `num_timesteps=5e8`, train
  δ=0.04). **ONE scientific change:** add a per-step reward term
  `r_brake = -w_brake * v_planar * max(0, 1 - d_clear/d_margin)` with **fixed** `w_brake=2.0`,
  `d_margin=0.5 m`; `d_clear` = ground-truth signed surface clearance to nearest obstacle
  (env-side, same geometry as collision detection; actor obs unchanged LIDAR-only). All other
  reward weights at §12.1 defaults. **Free add-on:** select the eval checkpoint per seed by
  best brax-logged TRAINING reward (leakage-free), uniformly across all 3 seeds; analyzer also
  reports the final-checkpoint composite for anchor comparability. Eval = unified
  `main.py evaluate`, six-density sweep, determinism flags. 1+2 seed protocol (seed 1, then 2,3
  unless cratered <10%).
- **Expected outcome:** mid-band recovers — δ=0.12 81→~86–89, δ=0.08 88→~90 (collisions
  converted to slow successes); δ=0.16 retention RETAINED ≥70% (light/tight calibration
  protects the perception win); δ≤0.04 held ≈ anchor (term inactive in the open). Composite
  85.33 → **target ~87–88**, with the 3-seed CI lower bound clearing the 85.83 bar.
- **Expected falsification:** Hypothesis H — adding a light velocity-coupled clearance (braking)
  reward to d06's density-invariant PointNet policy recovers the mid-band collisions without
  eroding the perception-driven δ=0.16 win — is **FALSIFIED** if the 3-seed weighted composite
  does NOT clear the privileged_rl bar 85.83 robustly (mean ≥ ~86.5 AND CI lower bound > 85.83),
  OR if δ=0.16 retention drops below ~70% (braking eroded the perception win), OR if δ=0.12 does
  not recover toward the anchor (89). All three must hold; any one failing falsifies H.
- **Anchor reference:** `["privileged_rl"]` (non-provisional, non-abandoned; bar = 85.83).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Immutables self-check: pass — see below

## §5 immutables self-check (positive evidence per item)
1. **Perception LIDAR only:** the braking term reads ground-truth clearance env-side at TRAINING
   time only; the actor's observation is unchanged (LIDAR + base + k=1 action history, 69D) —
   reward ≠ perception (same privilege privileged_rl-B1 used for its critic). No depth/camera/RGB
   added — OK.
2. **Locomotion frozen:** no change to the loco checkpoint; `EXP_LOCO_CKPT` absolute path reused
   verbatim; no gradients into the joint controller — OK.
3. **Environment fundamentals fixed:** physics, 30×30 m room, and obstacle generation logic are
   untouched; the new term only reads existing `info['obstacle_positions']` to compute clearance —
   OK.
4. **Evaluation pipeline fixed:** unchanged six-density sweep + fixed composite weighting (divisor
   9.0); only the target density varies; the checkpoint add-on selects WHICH trained checkpoint is
   fed to the unchanged evaluator (by train-reward, not by the eval composite → no eval-pipeline
   or test-set change) — OK.
5. **Training-data scale fixed:** pure RL, no demo dataset; from-scratch PPO at the same 5e8-step
   budget as d06-B1 / the anchor; no 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable:** the PointNet set-encoder is the existing aux head AROUND
   the unchanged core MLP; the braking term adds NO module and NO parameters — OK.
7. **Env = Go1NavigationForestEnvV5:** the d06 config targets V5 (not V3, not a new variant) — OK.
8. **No curriculum:** `w_brake=2.0` and `d_margin=0.5 m` are CONSTANT for the entire run; the
   per-step penalty varies with the robot's state (speed, clearance) but the WEIGHTS do not vary
   across training steps; train density stays δ=0.04 throughout; no density/room/weight schedule —
   this is a fixed state-dependent reward, NOT curriculum (§5: "reward weights … must not vary
   across training steps") — OK.

All 8 clear → finalize. No revision needed.
