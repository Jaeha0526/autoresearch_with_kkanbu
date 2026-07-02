# Iteration 1 — Stream `d07`, Batch 1

## Design context considered
- **Unknowns (summary_so_far §6):** the only metric that moves the composite is the
  OOD high-density tail (δ=0.12 @2.0×, δ=0.16 @2.5×); the open question is whether a
  *density-invariant representation* transfers a strong base's in-distribution skill
  to that tail, attributably, while staying distinct from d06.
- **§12.6 anchor:** d06–d07 are cross-paradigm hybrids / architectural extensions on a
  paradigm result; brainstormer designs freely from paradigm priors, blind to siblings.
- **§5 / §12.8 anchors:** auxiliary modules and added losses around the immutable
  (512,256,128) core are free; input augmentation with a fixed strength distribution is
  not curriculum (training obstacle density stays δ=0.04).
- **Immutables block (§5, all 8):** held in view; see self-check below.
- **Available anchors (non-provisional, none abandoned):** privileged_rl 85.83,
  pure_rl 83.00, pil_control 78.72, pil_trajectory 63.39, offline_rl 62.98.

## Proposal reasoning
**Why a representation-DG hybrid, not offline→online.** d06 is the likely taker of the
canonical offline→online / BC+RL-residual hybrid (§12.6 names offline→online as THE
example; websearch flags this family as the collision risk). To stay distinct, d07
should attack the *same* failure (OOD tail) through a *different* theory of action:
density invariance of the LIDAR representation, learned by a purely supervised base —
no RL stage at all, so it cannot be confused with any offline→online combination.

**Why PIL-Control BC as the base.** (a) It is the cleanest carrier for input
augmentation + a same-scene consistency loss: supervised, deterministic targets, two
augmented views share one expert action label — trivial to add (DrQ/SelfReg pattern).
(b) Its lineage is a single paradigm (pil_control), so the hybrid's gain is attributable
to the added mechanism rather than to mixing paradigms. (c) Its anchor (78.7) has a soft
tail (70%/62% at δ=0.12/0.16) with plenty of headroom — exactly the regime the mechanism
targets. Basing on PPO (83.0) would require RL-side augmentation (DrQ-style) and risks
confounds + collision with d06's RL flavor; BC is the lower-risk, more-attributable base.

**Why augmentation + consistency together (one mechanism, two coupled parts).** The
theory of action is: the δ=0.04 source has one LIDAR sparsity statistic; the policy
overfits to it and collapses when beams get denser/occluded at high δ. Manufacturing
*multiple effective densities from the single source* (DDFE, arXiv:2312.12098) via
beam-dropout / range-resample augmentation, and adding a SelfReg-style consistency loss
(arXiv:2104.09841) that pulls the two augmented views' policy features together, forces a
representation invariant to beam sparsity. Augmentation alone gives data diversity;
consistency alone gives no new densities — they are one mechanism. This is a hybrid slot,
not a one-knob tuning slot, so a coupled two-part intervention is appropriate; both parts
serve the single density-invariance hypothesis, keeping the result attributable.

**Alternatives weighed and rejected.**
- *Multi-teacher distillation (angle #2):* strong but needs 3 teachers + a DAgger loop —
  heavier infra, more confounds, and the gain (paradigm ensembling) is a different
  hypothesis. Hold for a later batch; angle #1 is cheaper and more on-point.
- *PointNet density-invariant encoder (§12.8):* architecturally elegant and legal as an
  auxiliary head, but swapping the LIDAR encoder + adding augmentation = two mechanisms,
  hurting attributability. Keep the default LIDAR MLP front-end; isolate augmentation.
- *BC+RL residual / offline→online:* rejected as the d06-collision family.

**Anchor reference.** The lineage derives solely from PIL-Control BC. Per ADR 0009,
anchor_reference = ["pil_control"]; the interesting-threshold = max referenced mean =
78.72. (privileged_rl/pure_rl are NOT in the lineage, so not referenced, even though
they are numerically higher — referencing them would misstate the derivation.)

## Proposal
- **Category:** cross-paradigm hybrid — representation domain-generalization
  (PIL-Control BC + density-perturbation LIDAR augmentation + same-scene consistency loss)
- **Motivation:** OOD high-density collapse is the dominant cross-paradigm failure and the
  only regime the composite rewards. If the collapse is a representation overfit to the
  δ=0.04 LIDAR sparsity statistic, manufacturing multiple effective densities from the
  single source + a consistency regularizer should yield a density-invariant policy that
  lifts the δ=0.12/0.16 tail — without changing the env's fixed training density.
- **Concrete config:**
  - **Base:** PIL-Control velocity BC on the existing canonical demos
    `data/imitation/forest/v5_clean.hdf5` (reused, NOT regenerated). Match the pil_control
    anchor recipe as closely as known so the delta is attributable: core MLP (512,256,128)
    via `pil_forest_config.py`; `--num-steps 600000 --batch-size 1024 --learning-rate 1e-3
    --lr-schedule cosine --warmup-steps 1000`; `action_history_len` matched to the anchor's
    k (anchor obs_dim=66 ⇒ k=0; slice the 75D bundle with `tools/slice_obs_to_hist1.py`
    pattern / k=0 keep `obs[:66]`). Eval via the per-stream
    `Go1NavigationForestEnvV5/pil_control/evaluation_config.py` (`pil_mode`, raw actions).
  - **Added mechanism (the only delta vs anchor):** in `bc_trainer.py`, per minibatch
    build TWO augmented views of the 64-beam LIDAR slice `obs[2:66]`:
    (i) **beam dropout** — set a random fraction p of beams to the no-return / max-range
    sentinel; (ii) **range resample / jitter** — multiplicative jitter on returned ranges.
    p sampled i.i.d. per-sample from a FIXED `U(0, p_max=0.4)` — **constant across all
    training steps (no ramp/schedule)**. BC L2 (or NLL) loss on each view against the
    shared expert velocity. Add **consistency loss** = L2 between the two views' penultimate
    feature vectors (SelfReg-style, no negatives), weight `λ_consistency = 0.5` (tune in
    {0.1, 0.5, 1.0} if seed-1 underperforms). Base + LIDAR layout, core MLP, and eval all
    unchanged; the consistency term reads the existing penultimate activation — no new core
    layers.
  - **Seeds:** 1+2 staging (seed 1 first; launch seeds 2,3 unless composite < 10%).
- **Expected outcome:** primary metric = weighted composite. pil_control tail is 70%
  (δ=0.12) / 62% (δ=0.16). Expect the consistency-augmented policy to lift the tail by
  ~+6–10 pp each while holding the saturated low-δ cells, raising the composite from the
  pil_control anchor 78.72 toward ~82–85. Δ vs anchor (pil_control 78.72): +3 to +6
  composite points, concentrated in δ≥0.08.
- **Expected falsification:** Hypothesis H (density-perturbation LIDAR augmentation + a
  same-scene consistency regularizer on PIL-Control BC produce a density-invariant
  representation that lifts the OOD high-density tail) is FALSIFIED if the weighted
  composite does not exceed the pil_control anchor (78.72) by ≥ 3 pp, OR the mean of the
  δ=0.12 and δ=0.16 success rates does not rise ≥ 5 pp above the pil_control anchor tail
  (above the ±1.4 pp eval-determinism floor; run with XLA-deterministic flags for the
  ±0.3 pp floor).
- **Anchor reference:** ["pil_control"]  (threshold = 78.72; ADR 0009)

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Immutables self-check: pass — see below

## §4.5 Immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only** — augmentation operates ONLY on the 64-beam LIDAR slice
   `obs[2:66]`; no depth/camera/RGB feature added — OK.
2. **Locomotion frozen** — BC trains the navigation policy only; the loco checkpoint is
   referenced read-only by the eval wrapper, no gradients into it — OK.
3. **Environment fundamentals fixed** — physics, 30×30 m room, and obstacle-generation
   logic untouched; augmentation perturbs the *emitted observation*, not the world — OK.
4. **Evaluation pipeline fixed** — standard six-density sweep via the per-stream
   pil_control `evaluation_config.py` + fixed composite weighting; only target density
   varies — OK.
5. **Training data scale fixed** — reuses the existing ~10k-scale `v5_clean.hdf5`;
   augmentation creates on-the-fly views, not new demos; no 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable** — student instantiated via `pil_forest_config.py`
   core; consistency loss reads the existing penultimate activation, adds NO core layer —
   the only auxiliary cost is a per-batch augmentation + an L2 term — OK.
7. **Env Go1NavigationForestEnvV5** — demos were collected on V5; eval runs on V5; no V3 —
   OK.
8. **No curriculum** — training obstacle density stays FIXED at δ=0.04; room/obstacle
   params/reward/goal distribution unchanged across steps. The augmentation strength p is
   drawn i.i.d. from a FIXED `U(0,0.4)` every step with NO ramp/schedule, so it does not
   vary the training distribution over time; input observation augmentation is not a
   change to the env's obstacle density — OK.
All 8 clear → finalize.
