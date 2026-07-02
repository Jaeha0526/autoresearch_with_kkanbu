# Iteration 1 — Stream `d08`, Batch 1

## Design context considered
- **Unknowns (summary_so_far §6):** does structural density-invariance transfer
  to OOD density robustness on the V5 forest sweep; is any gain concentrated at
  high density (curve *shape*, not a uniform lift); cheapest vehicle to isolate
  the head's effect; plain PointNet vs PointNet++ MSG.
- **§12.8 anchors:** PointNet "set view: permutation-invariant; density-invariant
  by construction"; PointNet++ "partially in scope if d08-d09 explores it";
  "auxiliary perception heads around the core are free."
- **§5 immutables:** core MLP (512,256,128) fixed (aux modules free); LIDAR-only;
  frozen loco; V5; six-density eval; ~10k demo scale; no curriculum.
- **§12.6 / §4.5:** d08 anchorless (`anchor_reference=null`); bar = falsification
  clause; single-seed final allowed if hypothesis falsified at seed 1.
- **Websearch:** strongest genuine lever = density-invariant set-encoder head;
  world-model route flagged risky (curriculum dependence in published nav WMs).
- **Sibling framing:** pil_control anchor (78.7) is a flat-MLP velocity-BC
  student → natural same-vehicle A/B and a ready flat-MLP density curve.

## Proposal reasoning
**Why this category (novel perception architecture — density-invariant set
encoder).** d08 must be a genuinely new idea outside the 5 *training* paradigms
and must teach why policies generalize across density. The 5 paradigms differ in
*how the policy is trained*; none of them changes the *perceptual inductive bias*
through which density is seen. A set/point-cloud view of the 64 LIDAR beams is
exactly such a new axis: it is orthogonal to the training paradigm and makes a
sharp, falsifiable prediction tied to the project's central OOD axis (density).
§12.8 explicitly names PointNet as "density-invariant by construction" but that
claim has never been *measured* on the V5 density sweep — testing it (win or
lose) is a genuine finding, not local tuning.

**Why this concrete config.** The hypothesis is about the *perception head*, so
the experiment must isolate the head and hold everything else fixed. I choose
**behavior cloning (PIL-control velocity)** as the training vehicle because it
(a) is fast and deterministic (cheap for an anchorless single-seed-first slot),
(b) reuses the existing 10k `v5_clean.hdf5` demos (no §5 data-scale violation, no
regeneration), and (c) already has a flat-MLP baseline (the pil_control anchor),
giving a clean same-vehicle A/B and a ready flat-MLP density curve for the
degradation-slope comparison. The head replaces the raw 64-beam flatten with a
PointNet set encoder: each beam → a 2D point `(r·cosθ, r·sinθ)` (LIDAR-only,
geometry preserved), a *shared* per-point MLP φ: 2→64→128, then symmetric
max-pool + mean-pool → 256-dim global descriptor → linear → 128-dim. This 128-dim
descriptor is concatenated with the 2D goal + k=1 action history (3D) and fed to
the **immutable** core MLP (512,256,128) → 3D velocity. The set head sits BEFORE
the core MLP; only the core's input-layer width adapts (input dim is not part of
the immutable hidden sizes). Symmetric pooling makes the representation invariant
to beam ordering/indexing and robust to how many beams return near hits — the
structural mechanism that should, if the hypothesis holds, flatten the OOD drop.

**Why the degradation-ratio falsification.** A method that lifts every density
equally is "a better student," not a density-generalization insight. The genuine
claim is about curve *shape*: the set head should retain a larger fraction of its
δ=0.04 success at high density than a flat-MLP head does. I define a
high-density **retention ratio** R = mean(success at δ∈{0.08,0.12,0.16}) /
success at δ=0.04, computed for the set-head student and for the flat-MLP
PIL-control baseline (same vehicle/data/core). This is robust even if the set
head's absolute composite is lower, and it directly tests the websearch's
"beats flat-MLP more at OOD than in-distribution" framing.

**Alternatives weighed and rejected.**
- *PointNet++ MSG as the primary head* — the purpose-built density-adaptive
  operator, but multi-scale grouping adds implementation + tuning risk for a
  single-seed anchorless first slot; if plain set-pooling shows signal, MSG is
  the natural batch-2 escalation. Rejected as primary, kept as follow-up.
- *World-model (Dreamer) route* — websearch flags that published nav WMs get
  density robustness from curriculum (§5-forbidden); high risk to keep the core
  MLP as a pure actor with WM aux-only and still win. Rejected for batch 1.
- *Generative occupancy-completion / JEPA aux head* — viable fallbacks, but they
  add an auxiliary *loss* and a reconstruction target; the set-encoder route is a
  cleaner single-variable test of the density-invariance hypothesis and reuses
  data as-is. Held as fallbacks (d09 or later d08 batches).
- *RL vehicle (PPO) instead of BC* — slower, noisier, and would confound the
  architecture effect with exploration variance; BC isolates the head far more
  cleanly. Rejected.

## Proposal
- **Category:** novel perception architecture — density-invariant LIDAR
  set-encoder head (PointNet set view) feeding the immutable core MLP.
- **Motivation:** §12.8 asserts a set view of LIDAR is "density-invariant by
  construction," but this has never been measured on the V5 density sweep. d08
  tests whether that structural inductive bias actually buys OOD-density
  robustness — a genuine finding about *why* policies generalize across density,
  win or lose. Orthogonal to all 5 training paradigms.
- **Concrete config:**
  - *Vehicle:* PIL-control velocity BC, `python src/navigation/main.py train
    pil-control data/imitation/forest/v5_clean.hdf5` with k=1 (69D obs; slice via
    `tools/slice_obs_to_hist1.py` per §5), same optimizer/schedule/steps as the
    pil_control baseline. Reuse existing demos — no regeneration.
  - *New module:* `PointNetLidarHead` in `src/navigation/networks/` — per-beam
    point `(r·cosθ, r·sinθ)` from the 64 LIDAR ranges (LIDAR-only); shared
    per-point MLP φ: 2→64→128; max-pool ⊕ mean-pool → 256 → linear → 128-dim
    descriptor. Concatenate with 2D goal + 3D (k=1) action history → core MLP
    `(512,256,128)` → 3D velocity. Selectable via a `perception_head` flag in the
    PIL student network / `pil_forest_config`; default flat-MLP head unchanged.
  - *Comparison:* set-head student vs the existing flat-MLP PIL-control baseline
    (same data/vehicle/core), full six-density eval via
    `Go1NavigationForestEnvV5/pil_control/evaluation_config.py`.
  - *Seeds:* seed 1 first; launch seeds 2+3 only if not cratered/falsified
    (§4.4); single-seed final permitted if falsified (§12.6).
- **Expected outcome:** the composite metric (high-density-weighted, §2) should
  move via *high-density* success. Concretely, the set-head student's high-density
  retention ratio R should exceed the flat-MLP baseline's R by ≥5 pp; absolute
  composite expected in the 78–86 band (around/above pil_control 78.7, plausibly
  approaching the pure_rl/privileged_rl ceiling if the OOD-shape gain is real) —
  but the *finding* is the retention-ratio delta, not the absolute number.
- **Expected falsification:** Hypothesis H_d08 (a density-invariant PointNet
  set-encoder LIDAR head generalizes to OOD density better than a flat-MLP head,
  with training paradigm/data/core-MLP held fixed) is **FALSIFIED if** the
  set-head student's high-density retention ratio R = mean(success at
  δ∈{0.08,0.12,0.16}) / success(δ=0.04) does **not** exceed the flat-MLP
  PIL-control baseline's R by at least 5 percentage points (i.e. the set head
  shows no larger OOD-relative advantage than it does in-distribution).
- **Anchor reference:** `null` (d08 anchorless by construction, §4.5 / §12.6).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Immutables self-check: pass — see below

## Immutables self-check (§4.5, positive evidence for all 8)
1. **Perception LIDAR only:** head input is the 64 LIDAR beams re-expressed as 2D
   points (r,θ→x,y) plus 2D goal + action history; no depth/camera/RGB — OK.
2. **Locomotion frozen:** PIL-control trains only the navigation student; the loco
   checkpoint is referenced read-only, no gradients flow into it — OK.
3. **Environment fundamentals fixed:** uses V5 forest env unchanged; no change to
   physics, 30×30 m room, or obstacle generation — OK.
4. **Evaluation pipeline fixed:** scored on the standard six-density sweep with
   fixed composite weights via the pil_control eval config; only target density
   varies — OK.
5. **Training-data scale fixed:** reuses existing `v5_clean.hdf5` (~10k demos);
   no regeneration, no 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable:** the set encoder is an auxiliary
   perception module BEFORE the core; core hidden sizes unchanged; only the core's
   input-layer width adapts (input dim is not an immutable) — OK.
7. **Env = V5:** `Go1NavigationForestEnvV5` (pil_control config), not V3/variant — OK.
8. **No curriculum:** trains on the fixed δ=0.04 demo set throughout; no density/
   room/obstacle/reward schedule; LR/warmup are optimization-side schedules,
   explicitly permitted — OK.
All 8 clear → finalize.
