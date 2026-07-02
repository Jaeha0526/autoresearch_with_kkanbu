# Summary So Far — Brainstormer, Stream `d06`, Batch 2

## 1. This stream-batch's websearch findings
(`websearches/d06/batch_2/report.md`)
- **The braking lever is real and §5-legal.** The field form with the most support
  for inducing slowdown in clutter without a curriculum is a **velocity-dependent
  collision / proximity penalty** — TTC- or clearance-coupled, i.e. penalize
  *proximity × forward-speed*. Safety-potential/TTC-shaped policies "initiate braking
  earlier and with greater magnitude," trading a *marginal* timeout increase for fewer
  collisions ([MDPI Electronics 2025](https://www.mdpi.com/2079-9292/14/22/4446);
  [AAMAS 2023 Tfresh](https://dl.acm.org/doi/abs/10.5555/3545946.3598797);
  expected collision *time* couples distance AND relative velocity — [Han 2022](https://arxiv.org/abs/2203.10229)).
- **CALIBRATION CAVEAT (critical risk):** an over-large or *flat* collision-weight bump
  causes **over-conservatism in dense clutter and ERODES OOD generalization** (racing
  work removed collision penalties to *improve* OOD —
  [arXiv 2604.16702](https://arxiv.org/html/2604.16702)). Use a **LIGHT, velocity-coupled**
  term, not a big flat `collision=-10 → much-more-negative` change.
- **Sign is decisive.** d06 must REWARD slowdown-in-clutter (penalize speed *near*
  obstacles) — the inverse of the [Frontiers 2023](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full)
  template, which *rewards* speed (flagged as a sign counter-example).
- **Free checkpoint lever.** d06 seed_1's low outlier is a **textbook PPO late-training
  degradation** (reward 259.7@146M → 236.2@501M-final), fixable with ZERO retrain by
  **best-by-(eval|train)-return checkpoint selection** — verify the anchor's checkpoint
  protocol first for delta comparability ([arXiv 2511.09864 UGCS](https://arxiv.org/pdf/2511.09864);
  [arXiv 2503.01491 PPO collapse](https://arxiv.org/html/2503.01491v1)).

## 2. Project conventions for this stream
Verbatim from program.md:
- §5 (free): "**Reward structure (RL only)** — shaping terms, collision weighting,
  curricula. `velocity_smoothness_scale` is an available knob."
- §5 (immutable, curriculum): "**Training distribution is fixed throughout training (no
  curriculum learning).** The training-time obstacle density (δ=0.04), room size
  (30×30 m), obstacle generation parameters, **reward weights**, and goal distribution
  must not vary across training steps within a single run. Optimization-side schedules
  (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted —
  these are not curriculum."
- §5 (immutable, perception): "**Perception modality**: LIDAR only. No depth, no camera."
- §5 (immutable, core MLP): "**Network hidden sizes for the core policy MLP**:
  `(512, 256, 128)`. Non-negotiable. Auxiliary modules around the core MLP may have
  their own dimensionalities — those are free."
- §12.1 reward weights (the §5-legal knobs): "`collision = -10` … `fall = -50`,
  `goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`, `boundary = -0.5`
  … `velocity_smoothness = -1`: tunable knob (streams 1-2 and 10-11)."
- §12.2 privileged_rl asymmetric AC: critic reads `privileged_state`, actor LIDAR-only;
  asymmetry is env-side via `strategy="privileged_rl"` in
  `go1_navigation_forest_env_v5.py` — the recipe d06 builds on.

## 3. Within-stream prior cards (R5)
- **d06-B1** (`experiment_cards/d06/batch_1/B1.json`) — category: cross-paradigm hybrid =
  privileged asymmetric AC + density-invariant PointNet LIDAR set-encoder (aux head around
  the immutable core MLP). **Status: complete.** 3-seed composite **85.33 ± 2.61**, CI
  [82.17, 87.39]. Bar = privileged_rl anchor **85.83** → Δ = **−0.50, CI SPANS the bar →
  FAVORABLE-but-INCONCLUSIVE**; falsification TRIGGERED (did not clear +1.5pp = 87.33).
  - **Mechanism (parts 6-7):** the **+8pp δ=0.16 win** (72%, robust 70/73/73 all 3 seeds)
    is a **PERCEPTION effect** — the PointNet density-invariant set-encoder — **NOT control**
    (planar speed un-modulated by density, ratio 0.98–1.01). d06's control law is
    **"FAST, NO-BRAKE"** (speed ~1.49, timeout≈0, collision-capped 25.3%@0.16). This
    brake-less law **BREAKS the mid-band** (δ=0.12 −8, δ=0.08 −3, δ=0.04 −4) → cancels the
    densest-cell win → net parity.
  - **seed_1 outlier (82.17)** = a **CHECKPOINT-SELECTION loss** — over-trained past
    reward peak (259.7@146M → 236.2@final 501M, eval'd the FINAL not best ckpt).
  - Recipe (card part 3 / build_notes): `configs/Go1NavigationForestEnvV5/d06/`,
    actor `pointnet_privileged_actor.py` (PointNet set-encoder → immutable core MLP),
    privileged MLP critic UNCHANGED, `action_history_len=1` (69D), `RESTORE=None`
    (from-scratch), rl_config lr 1e-3 / entropy 7e-5, `num_timesteps=5e8`. Eval = unified
    `main.py evaluate`, six-density sweep, FINAL numbered checkpoint.
- d06's own anchor: none (`state/anchors/d06.json` absent — d06 scored against its
  `anchor_reference`, not a self-anchor).

## 4. Cross-stream R5 cards relevant to this stream
- **privileged_rl-B1** (`experiment_cards/privileged_rl/batch_1/B1.json`, complete) —
  +16D ground-truth nearest-K clearance on the **critic only**; 3-seed **86.56 ± 2.42**,
  CI [84.33, 89.17]. **Directly relevant (d06-B1 Turn 3 contrast):** privileged_rl-B1
  reaches the SAME δ=0.16 lift (75.3%) as d06 but via the **OPPOSITE control law** —
  "**slow, braked**" (speed ~1.21 ≈ 23% slower, timeout 0→6.3%, collision **18%** vs
  d06's 25.3%). It is a **collision→timeout caution dial**; its part-7 counterfactual:
  recovering the mid-band → composite **89.48**. **The braking d06 lacks is what
  privileged_rl-B1 has** — d06-B2 imports it via *reward* (vs privRL's enriched-critic
  route). privRL-B1 also eval'd the FINAL checkpoint (consistent anchor protocol).
- Other streams: not informative for this slot (pure_rl-B2 tests the same lever family
  per WS open-Q4 but has no completed card to fold in).

## 5. Reopen candidates in this stream
None. d06-B1 `reopen_candidate: false`; no prior skipped candidates.

## 6. What is UNKNOWN
1. **Can a fixed, §5-legal velocity-coupled braking reward recover d06's mid-band
   (δ=0.08–0.12) collisions WITHOUT eroding the perception-driven δ=0.16 win (72%)?**
   d06 has perception + speed but lacks the brake; privRL-B1 proves the brake recovers
   collisions at the same ceiling — but via the critic, on a flat-MLP actor.
2. **Calibration / sign:** what weight + clearance margin is LIGHT enough to convert
   mid-band collisions into recoverable slowdowns but NOT over-conservatize the densest
   cell or the saturated δ≤0.04 cells (the WS's central risk)?
3. **Composition:** does the braking term compose with the density-invariant PointNet
   head, or does forced slowdown wash out the max-pool invariance behind +8pp@0.16?
4. **Checkpoint selection:** does best-by-train-reward (leakage-free proxy) recover
   seed_1's mid-band for free, and is it comparable to the anchor (which used its FINAL
   checkpoint — `state/anchors/privileged_rl.json` → `…000506880000`, no late degradation
   because warm-started)?
