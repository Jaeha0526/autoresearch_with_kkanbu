# Brainstormer Report — Stream `d06`, Batch 2

**Stream**: d06 (HYBRID)
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: cross-paradigm hybrid — keep d06's privileged asymmetric actor-critic +
  density-invariant PointNet LIDAR set-encoder (the confirmed perception win); ADD a LIGHT,
  §5-legal, curriculum-free **velocity-coupled clearance (braking) reward term** that imports
  privileged_rl-B1's collision→caution dial into d06's fast policy via *reward* (vs privRL's
  enriched-critic route). Free orthogonal add-on: best-by-train-reward checkpoint selection.
- **Motivation**: d06-B1 (85.33 ± 2.61, CI [82.17, 87.39], −0.50 vs bar 85.83, FAVORABLE-but-
  INCONCLUSIVE) proved that its **+8pp δ=0.16 win** (72%, robust 70/73/73) is a **PERCEPTION
  effect** (the PointNet density-invariant set-encoder), NOT control — the positive to preserve.
  Its mid-band loss (δ=0.12 −8, δ=0.08 −3) is a **brake-less CONTROL deficit** ("fast, no-brake",
  speed ~1.49, timeout≈0, collision-dominated). The cross-stream contrast (d06-B1 Turn 3) shows
  **privileged_rl-B1 reaches the SAME δ=0.16 ceiling "slow, braked"** (collision 18% vs d06's
  25.3%) via a collision→timeout caution dial that d06 lacks; privRL-B1's counterfactual values
  recovering that mid-band at ~+3 composite (→ ~89.5). Give d06's good perception the missing
  brake.
- **Concrete config**: Base = the **d06-B1 recipe verbatim** (`configs/Go1NavigationForestEnvV5/d06/`;
  `pointnet_privileged_actor.py` PointNet set-encoder → immutable core MLP (512,256,128); MLP
  privileged critic UNCHANGED; `action_history_len=1` / 69D; `RESTORE_CHECKPOINT_PATH=None`
  from-scratch; rl_config lr 1e-3 / entropy 7e-5; `num_timesteps=5e8`; train δ=0.04 fixed).
  **ONE scientific change** — add a per-step reward term, computed env-side in the d06/privileged
  branch of `_get_obs`/reward:

      r_brake = - w_brake * v_planar * max(0, 1 - d_clear / d_margin)

  with **fixed** `w_brake = 2.0`, `d_margin = 0.5 m`; `d_clear` = ground-truth signed surface
  clearance to the nearest obstacle (`dist - obstacle_radius(0.3) - robot_radius(0.3)`, the same
  geometry privileged_rl-B1 already computes from `info['obstacle_positions']`); `v_planar` =
  forward planar speed magnitude. The clutter factor is 0 beyond 0.5 m clearance and ramps to 1
  at contact → the term is **active only in genuine clutter, zero in the open**, and penalizes
  *speed-into-clutter* (correct sign → induces braking). Actor obs unchanged (LIDAR-only). All
  other reward weights at §12.1 defaults (no flat collision-weight bump). **Free add-on**: per
  seed, select the eval checkpoint by best brax-logged TRAINING reward (leakage-free — NOT the
  6-density eval composite), applied uniformly to all 3 seeds; the analyzer also reports the
  final-checkpoint composite for anchor comparability. Eval = unified `main.py evaluate`, six-
  density sweep, determinism flags. **1+2 seed protocol** (seed 1 first; seeds 2,3 unless seed-1
  composite < 10% cratered gate).
- **Expected outcome**: mid-band recovers — δ=0.12 81→~86–89, δ=0.08 88→~90 (mid-band collisions
  converted to slow successes, importing privRL-B1's mechanism); **δ=0.16 retention RETAINED ≥70%**
  (the tight 0.5 m margin + light w=2.0 keep the full-speed reactive survival that the PointNet
  perception delivers); δ≤0.04 held ≈ anchor (term inactive in the open). Weighted composite
  85.33 → **target ~87–88**, with the **3-seed CI lower bound clearing the 85.83 bar**. The free
  checkpoint fix removes the seed_1 over-training outlier, tightening the seed spread.
- **Expected falsification**: Hypothesis H — adding a light velocity-coupled clearance (braking)
  reward to d06's density-invariant PointNet policy recovers the mid-band collisions WITHOUT
  eroding the perception-driven δ=0.16 win — is **FALSIFIED** if the 3-seed weighted composite
  does NOT clear the privileged_rl bar 85.83 robustly (**mean ≥ ~86.5 AND CI lower bound > 85.83**),
  OR if **δ=0.16 retention drops below ~70%** (braking eroded the perception win), OR if **δ=0.12
  does not recover toward the anchor (89)**. All three conditions must hold; any one failing
  falsifies H. (Note: the standard "interesting" threshold is +1.5pp = 87.33; robust clearance =
  CI lower > 85.83.)
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence in
  iteration_1.md §"§5 immutables self-check"): (1) LIDAR-only — braking term reads ground-truth
  clearance at TRAIN time only, actor obs unchanged (reward ≠ perception, same privilege privRL-B1
  used); (2) loco frozen — checkpoint reused, no gradients in; (3) env fundamentals — only reads
  existing `info['obstacle_positions']`; (4) eval pipeline — unchanged sweep/weighting, checkpoint
  add-on selects by train-reward not eval-composite (no leakage, no pipeline change); (5) data
  scale — pure RL, same 5e8 budget, no scale-up; (6) core MLP — no module/param added; (7) env V5;
  (8) no curriculum — w_brake/d_margin CONSTANT across all steps, δ=0.04 fixed (state-dependent
  reward, not a schedule).
- **Anchor reference**: `["privileged_rl"]` (single paradigm-stream name; non-provisional,
  non-abandoned; bar = max referenced mean = **85.83**). Matches d06-B1's lineage and the d06/d07
  ADR 0009 policy (list of 1–2 paradigm stream names).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d06-B1 `reopen_candidate: false`; no prior skips) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | cross-paradigm hybrid (reward-side braking import) | Keep d06's PointNet density-invariant perception; add a LIGHT velocity×clearance braking reward (w=2.0, margin=0.5 m) to recover the mid-band without eroding the +8pp δ=0.16 win; free best-by-train-reward checkpoint fix for the seed_1 outlier | filled |
