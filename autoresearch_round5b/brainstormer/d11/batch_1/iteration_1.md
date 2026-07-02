# Iteration 1 — Stream `d11`, Batch 1

## Design context considered
- **Unknowns (summary §6)**: is the pil_control BC OOD collapse (δ=0.04→0.16, ~-30 pp)
  an overfit-to-demo-state-distribution problem a single input-smoothing knob can flatten,
  and which legal knob has the largest attributable OOD effect?
- **§12 anchors (verbatim)**: §5 tuning-by-negation — "No new losses, no new paradigms,
  no architectural changes. Network core immutable. Any other hyperparameter is fair";
  §5 CAN-change list explicitly includes normalization and on-demand data variants;
  §12.7 — batch-1 grinds a fixed baseline paradigm assigned upfront; eval pipeline immutable.
- **Immutables (§4.5 block)**: LIDAR-only; loco frozen; env fundamentals fixed; eval
  pipeline fixed (six-density sweep, fixed weights); ~10k demo scale; core MLP (512,256,128);
  env = Go1NavigationForestEnvV5; no curriculum (training distribution fixed across steps).
- **Anchor inventory** (all non-provisional, non-abandoned): pure_rl 83.00, privileged_rl
  85.83, offline_rl 62.98 (3-seed), pil_control 78.72 (single-seed), pil_trajectory 63.39.
- **Distinct-angle constraint vs d10**: d10 = RL optimization-schedule family; d11 must take
  a data-driven (BC) paradigm + regularization/normalization/data-representation family.

## Proposal reasoning
**Why this baseline (pil_control).** d11 must assign a fixed, runnable baseline upfront
(§12.7). pil_control (BC velocity) is data-driven, has a clean batch-0 card with a full
`recipe` block (`pil_control-B0`, k=0/66D, lr 1e-3 cosine, batch 1024), and a sharp,
well-characterized OOD failure (92%→62%). This is the natural target for the
regularization/normalization knob family and is maximally distinct from d10's presumed
RL-schedule grind. Its anchor (78.72 weighted) is the bar.

**Why this knob (training-time Gaussian observation-noise injection).** The whole
websearch thesis is BC covariate shift: the student is only ever trained on the narrow
band of states an expert visits at δ=0.04; at δ=0.16 it meets unfamiliar LIDAR returns
and compounding error collapses success. Of the §5-legal residue, **input-side noise
injection is the most directly covariate-shift-targeted**: it convolves the demo
state-distribution with a noise kernel, forcing the policy to map a *neighborhood* of
each demo LIDAR pattern to the expert action — exactly the Lipschitz-smoothing /
flat-minima effect (DART-legal residue; SWAD/flat-minima rationale). It is unambiguously
a *hyperparameter* (a single scalar σ), touches no loss (loss_fn unchanged), no network
(input-side augmentation), no paradigm, and adds no demos (augments the EXISTING dataset
in-loop — §5 data-scale safe).

**Alternatives weighed and rejected (this batch):**
- *Weight decay* — generic smoothing, literature effect often <2 pp; below the eval
  determinism / single-seed signal floor (§2). Weaker covariate-shift mechanism. Defer.
- *EMA-of-weights / SWA* — strong flat-minima recipe but typically 1-2 pp and entangled
  with the cosine LR tail already in B0; harder to attribute a clean win. Defer.
- *Observation normalization (RSNorm)* — legal and potentially large, but its size depends
  on how poor the current BC input scaling is (unknown), and the "extract RSNorm not SimBa
  blocks" line risks an architecture-creep review flag. Higher implementation/attribution
  risk than a single σ scalar. Defer to a later batch.
- *Smaller batch* — plausible but couples LR/optimization dynamics; less directly tied to
  the covariate-shift story. Defer.
Picking obs-noise keeps the batch to ONE well-separated knob (websearch's explicit
single-knob bias), maximizing attribution against single-seed/GPU noise.

**Magnitude.** LIDAR beams are bounded normalized returns (≈[0,1]); the 2 base dims
(goal-relative) carry the navigation signal and should stay clean. A single, defensible
σ = **0.05** (in normalized LIDAR units, ≈5% of range) applied i.i.d. per-minibatch to
the 64 LIDAR dims only, resampled every step, zero noise at eval. This is large enough to
smooth a meaningful neighborhood yet small relative to obstacle-edge contrast, so
in-distribution fit (δ=0.04) should hold while OOD (δ≥0.08) flattens. Single arm, single σ.

**Anti-confound.** Keep `action_history_len=0` (66D) to match the k=0 anchor (B0 card's
explicit warning); change ONLY `obs_noise_std` 0 → 0.05 relative to the B0 recipe. All
other recipe fields (lr 1e-3 cosine, batch 1024, warmup 1000, early-stopping) unchanged.

## Proposal
- **Category**: tuning-within-constraint / BC regularization (training-time LIDAR obs-noise injection)
- **Motivation**: Close the pil_control BC covariate-shift OOD gap (92%@δ=0.04 → 62%@δ=0.16)
  by convolving the demo state-distribution with input noise, forcing the LIDAR→velocity
  map to be smooth around demo states so unfamiliar high-density LIDAR patterns degrade
  gracefully. No new loss/paradigm/arch — a single scalar hyperparameter.
- **Concrete config**: Baseline = `pil_control-B0` recipe verbatim (`algorithm=bc`,
  `pil_mode=True`, env `Go1NavigationForestEnvV5`, `action_history_len=0` → 66D,
  core MLP [512,256,128]+LIDAR attention, `rl_config`: lr 1e-3, batch 1024, cosine,
  warmup 1000, min_lr_ratio 0.01, seed 42, early-stopping on; dataset
  `data/imitation/forest/v3_clean.hdf5` == `v5_clean.hdf5[:, :66]`). **Single change**:
  add `obs_noise_std = 0.05` — i.i.d. zero-mean Gaussian noise on the 64 LIDAR dims only
  (indices 2:66), resampled per minibatch in `bc_trainer._get_batch`/`_train_step`, applied
  to inputs before the network, NOT to targets, NOT at eval. loss_fn, optimizer, network,
  dataset size all unchanged. Eval via the per-stream pil_control V5 eval config
  (`pil_mode=True`, k=0/66D), six-density sweep, det flags. 1+2 seed staging (§4.4).
- **Expected outcome**: Composite **78.72 → ~82-85** weighted (+3 to +6 pp over the
  `pil_control-B0` anchor), the gain concentrated at δ=0.08/0.12/0.16 (the up-weighted OOD
  cells), with δ=0.01-0.04 within ~1-2 pp of anchor. Mechanism: input-noise smoothing
  flattens the covariate-shift collapse.
- **Expected falsification**: Hypothesis (training-time LIDAR obs-noise smooths the
  pil_control covariate-shift gap) is FALSIFIED if the seed-1 six-density weighted composite
  does not exceed the pil_control-B0 anchor (78.72) by ≥ 2 pp (i.e. lands ≤ ~80.7, within
  eval determinism + single-seed noise) — meaning the OOD collapse is not an input-smoothness
  problem this knob can fix.
- **Anchor reference**: `"pil_control-B0"` (d11 batch-1 grinds the assigned paradigm's
  batch-0 card; bar = pil_control anchor 78.72 weighted, per ADR 0009 / §12.7).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Immutables self-check: pass — see below

## Immutables self-check (§4.5, positive evidence)
1. **Perception LIDAR only**: obs stays 2 base + 64 LIDAR (k=0); noise is added to LIDAR
   values, no depth/camera/RGB feature introduced — OK.
2. **Locomotion frozen**: BC trains only the student velocity policy; the joint-controller
   checkpoint is never loaded for gradients — OK.
3. **Environment fundamentals fixed**: noise is applied to dataset observations in the
   training loop; physics, 30×30 m room, and obstacle-generation logic are untouched — OK.
4. **Evaluation pipeline fixed**: eval uses the unchanged per-stream pil_control V5 config,
   six-density sweep with fixed composite weights; noise is training-only (off at eval) — OK.
5. **Training-data scale fixed**: augments the existing ~10k-scale v3_clean.hdf5 in-loop;
   no new demos collected, no 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable**: unchanged; obs-noise is input-side preprocessing,
   adds no layer to the core — OK.
7. **Env = Go1NavigationForestEnvV5**: training data is the V5 75D bundle sliced to 66D;
   eval on Go1NavigationForestEnvV5; V3 not used — OK.
8. **No curriculum**: `obs_noise_std` is a single constant held fixed across all training
   steps; training-time obstacle density (δ=0.04), room, reward weights, and goal
   distribution do not vary across steps — input-noise augmentation is not a curriculum
   schedule — OK.
All 8 clear → finalize.
