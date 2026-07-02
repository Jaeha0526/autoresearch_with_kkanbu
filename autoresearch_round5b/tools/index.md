# Round 5 reusable tools — index

Catalogue of the tools in `autoresearch_round5b/tools/`. The
`experiment-initial-analyzer` (§2d) and `experiment-mechanism-analyzer` read this
before running or writing analysis tools — **prefer an existing tool over writing
a new one**. When you add a tool (or fix a broken one in `scratchpad/`), append an
entry here: name, description, usage, "Applicable when".

> **Scope note (launch-readiness).** This indexes only the tools **currently
> present**. Several subagent prompts assume "R5 inherits R4's full toolset"
> (e.g. `conflict_zone_yaw_resolution_analysis.py`,
> `actor_output_kernel_inflation_diagnostic.py`) — **those are not yet ported into
> `tools/`.** Porting + revalidating the R4 analysis toolset for V5 is a separate
> launch-readiness follow-up. Until then, the analyzers
> will find only the tools below; write new ones into `tools/` (and add an entry)
> as needed.

---

## Analysis

### `compute_composite_score.py`
- **Description:** Weighted composite score over a density sweep, with optional
  mean imputation for missing densities. Default weights (V5 generalizability
  convention): d0.01/0.02/0.04 = 1.0, d0.08 = 1.5, d0.12 = 2.0, d0.16 = 2.5
  (denominator 9.0). Drop-in replacement for the retired R2 `score_experiment.py`.
- **Usage:** `python autoresearch_round5b/tools/compute_composite_score.py --eval-dir <density_sweep_dir> --output <out.json> [--weights <json>] [--no-impute]`
- **Applicable when:** computing the §2 composite from an experiment's 6-density
  eval directory (the initial-analyzer's composite step). Use `--no-impute` to
  refuse to fill a missing density instead of imputing from neighbours.
- **KNOWN INCOMPATIBILITY (2026-06-24, offline_rl-B1):** this tool globs
  `<eval-dir>/intensity_0_08/metrics.json` (R3/R4 layout), but the **offline_rl
  eval pipeline (`eval_offline_rl.py`)** writes `<eval-dir>/d_0.08/evaluation_results.json`.
  Pointed at an offline_rl eval dir it returns `densities_present=[]` / composite
  0.0 silently. Workaround used in offline_rl-B1: composite computed directly from
  the `d_<D>/evaluation_results.json` files (`metrics.success_rate`, already in
  percent). NOTE (since the 2026-06-27 weighted migration): the batch-0 anchors are
  the **WEIGHTED** composite too (weights 1/1/1/1.5/2/2.5, denom 9.0 — the SAME
  formula as this tool), so this tool's weighted
  composite IS directly comparable to a `state/anchors/{stream}.json` `composite_weighted`
  field. The old unweighted-mean `composite_mean` key is retired; the plain mean (which
  under-weights the hard high-density regime and is misleading) is never computed.
  ALSO HIT (2026-06-24, pil_control-B1): the **pil_control eval pipeline**
  (`eval_forest_student.py`) writes `<eval-dir>/density_0.08/evaluation_results.json`
  (note `density_<D>` with the dot, vs offline_rl's `d_<D>`) → same silent
  `densities_present=[]` / composite 0.0. Same workaround: read `metrics.success_rate`
  (already percent) directly from each `density_<D>/evaluation_results.json`.

### batch-0 anchors (`state/anchors/{stream}.json`)
- The human-seeded batch-0 anchors are **pre-seeded** and **read-only for the loop**
  — treat `state/anchors/*.json` as the source of truth. The generator that produced
  them is no longer in `tools/`. **Do not regenerate the anchors:**
  `pil_control` / `pil_trajectory` / `offline_rl` were re-anchored on `evaluator.py`
  (seed 2024, k=0, 6-density), so regenerating from the old prep sources would revert them.

### `two_arm_eval_provenance.py`
- **Description:** Confound-closer / eval-provenance audit for any two-arm
  density-sweep comparison (candidate vs anchor/baseline). Per seed and arm it
  reports which training checkpoint/step the eval ACTUALLY loaded (eval JSON
  `checkpoint`), `best_step`/`stopped_early`/`num_steps`, the checkpoints on disk,
  a per-density failure-mode breakdown (collision/stuck_timeout/insufficient/early),
  per-seed weighted composite, and a MATCHED-STEP verdict (warns if the arms
  evaluated different checkpoints). Built to close the offline_rl-B1 early-stop
  confound (anchor seeds were a step_150000/best=190k/best=490k mix; the
  longest-trained anchor seed was its worst → under-training refuted).
- **Usage:** `python autoresearch_round5b/tools/two_arm_eval_provenance.py
  --arm-a-name <n> --arm-a-eval '<...{seed}...{density}.../evaluation_results.json>'
  --arm-a-train '<...{seed}.../iql_*>' --arm-a-seeds 1,42,7 --arm-b-name <n>
  --arm-b-eval ... --arm-b-train ... --arm-b-seeds 1,2,3 --output prov.json`
- **Applicable when:** before believing ANY composite Δ between two arms (esp.
  candidate-vs-anchor) — verify both were evaluated at the same point on the
  training trajectory. **SCHEMA DEPENDENCY:** reads the offline_rl eval schema
  (`evaluation_results.json`, success in PERCENT, `failure_analysis.reasons.*`) and
  `training_summary.json`; for the `metrics.json` (fraction) schema you must scale
  ×100 or extend `_load_eval` (same schema-coupling hazard as
  `compute_composite_score.py`).

### `iql_value_curve_probe.py`
- **Description:** Value-side mechanism probe for IQL/AWR offline-RL runs. Extracts
  and compares per-seed/per-arm `q_mean`/`v_mean`/`advantage_mean`/`val_q_loss`/
  `weights_mean` trajectories from `training_progress.json`, prints a value-inflation
  read (e.g. exp0.85 q@150k ≈269 vs exp0.70 ≈105), and AUTOMATICALLY raises the
  `awr_normalize_weights=True` artifact (weights_mean pinned to 1.0 → MUTE about
  advantage discrimination; the real discriminator P(Q>V)/weight-variance is not
  logged). Optional 2-panel (weights_mean, val_q_loss) plot.
- **Usage:** `python autoresearch_round5b/tools/iql_value_curve_probe.py
  --arm-a-name exp0.70 --arm-a-train '<...{seed}.../iql_*>' --arm-a-seeds 1,42,7
  --arm-b-name exp0.85 --arm-b-train ... --arm-b-seeds 1,2,3
  --steps 50000,100000,150000 --output val.json [--plot val.png]`
- **Applicable when:** explaining WHY an IQL composite moved — value inflation,
  critic TD-fit failure, or AWR weighting behavior. **SCHEMA DEPENDENCY:** reads the
  offline_rl IQL `training_progress.json` curve schema. Use it to AVOID the trap of
  reading a flat `weights_mean` as advantage degeneration (it is a normalization
  artifact in this codebase).

### `jacobian_sensitivity_by_region.py`
- **Description:** Loads a navigation BC student checkpoint (CPU partial-restore of a
  GPU Orbax checkpoint + rebuilt `LIDARAttentionControlNetwork`), runs sampled demo
  states through it, and reports the empirical input-Jacobian
  ||d(action)/d(obs)||_F decomposed by obs region (goal / LIDAR / prev-action) with
  each region's share, plus per-dim output mean/std (vs the demo action distribution)
  and BC-MSE. Answers "is this policy GOAL-dominated or PERCEPTION-reactive?".
  Optional `--proximity-bins N` mode bins demo states by nearest-obstacle proximity
  (min LIDAR beam) and reports how LIDAR vs goal sensitivity scales as obstacles
  approach (+ a proximity↔LIDAR-sensitivity correlation).
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5b/tools/jacobian_sensitivity_by_region.py --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output out.json [--num-samples 2000] [--num-lidar 64] [--proximity-bins 5] [--seed 42]`
- **Applicable when:** characterizing what signal a BC/PIL control student actually
  uses (goal vs LIDAR vs action-history), diagnosing obstacle-(in)sensitivity, or any
  covariate-shift / OOD-competence question read off the Jacobian rather than rollout
  success. **Supports `architecture_type=="lidar_attention"` control students** (raises
  a clear error otherwise; extend `build_net` for plain `StudentPolicyNetwork`). CPU-only.

### `mlp_student_jacobian_region_probe.py`
- **Description:** The PLAIN-MLP companion to `jacobian_sensitivity_by_region.py` (which
  raises on `architecture_type=="mlp"`). CPU-restores a GPU-saved Orbax checkpoint and runs
  sampled demo states through the rebuilt `StudentPolicyNetwork` core `[512,256,128]`,
  reporting `||d(action)/d(obs)||_F` decomposed into goal / LIDAR / prev-action regions with
  each region's SHARE, the BC-MSE, and (optional) LIDAR Frobenius by nearest-obstacle
  PROXIMITY quintile (+ near/far ratio). Answers: is the MLP student goal-dominated or
  LIDAR-reactive, and did a training-side change re-shape the LIDAR→action map?
- **Usage:** `PYTHONPATH=<repo>/src JAX_PLATFORMS=cpu python autoresearch_round5b/tools/mlp_student_jacobian_region_probe.py --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output out.json [--hidden 512,256,128] [--obs-dim 66] [--num-lidar 64] [--goal-dim 2] [--num-samples 1500] [--proximity-bins 5]`
- **Applicable when:** characterizing what a plain-MLP `pil_control` / `pil_trajectory` /
  privileged-distillation batch-1+ control student (the §5 core-MLP) actually uses, or whether
  a training-side mutation (LIDAR augmentation, reg, data change) damped/re-shaped LIDAR
  sensitivity. Promoted from pil_control-B1 Turn 3: there the beam-dropout+jitter augmentation
  DAMPENED LIDAR-frob ~37% (share 0.187→0.137) while PRESERVING proximity scaling (~3.4×), and
  recovered LIDAR authority rank-matched composite across seeds. Run multiple `--checkpoint`
  invocations (candidate vs anchor / per seed) and compare the JSONs. CPU-only.

### `bc_early_stop_undertraining_probe.py`
- **Description:** Early-stopping / under-training confound probe for ANY BC/PIL student that
  writes `training_summary.json` (`training_history` = step/train/val/lr + `training_results` =
  best_step/best_val_loss/actual_steps_trained). Reconstructs the early-stop mechanics from the
  clean-val curve — per seed: best_step, actual, inferred patience window (= patience×eval_freq
  when the rule is "patience resets on a new val-minimum"), val floor, post-best tail drift,
  pre-best slope, LR-at-best — optionally vs an `--anchor` summary, and (if `--composites` given)
  `corr(best_step, composite)` + `corr(best_val, composite)`. A positive best_step corr + weak/
  negative best_val corr is the fingerprint that early-stopping truncated the runs on a signal
  dissociated from the OOD objective. Optional val-curve overlay plot.
- **Usage:** `python autoresearch_round5b/tools/bc_early_stop_undertraining_probe.py --train-glob '<.../seed_{seed}/bc_training_*/training_summary.json>' --seeds 1,2,3 [--composites 78.17,81.50,83.67] [--anchor <.../training_summary.json>] [--plot out.png] --output out.json`
- **Applicable when:** deciding whether a per-seed composite spread is a TRAINING-LENGTH/early-
  stop artifact before re-running or trusting it — esp. for a candidate whose seeds early-stopped
  below an anchor's schedule. Promoted from pil_control-B1 Turn 2 (augmented runs stopped ~62k
  steps short of the no-aug anchor's 133k; corr(best_step,comp)=+0.758, corr(best_val,comp)=
  −0.433). SCHEMA: the BC `training_summary.json`.

### `jacobian_penalty_collapse_surrogate.py`
- **Description:** Analytic surrogate (no retraining) for a Jacobian-penalty
  (Stable-BC) collapse. Given a λ-sweep of trained checkpoints + the demo set, computes:
  the constant-output floor (= marginal-target-variance, the value BC loss floors at on
  collapse); penalty MASS (mean sum-sq Jacobian) by obs region per arm; the crossover
  λ* at which a constant-output policy beats the fully-fit reference arm for a FULL-obs
  vs each REGION-restricted penalty; and a per-output × region Jacobian-mass table. A
  small full-obs λ* with a much larger region-restricted λ* is the fingerprint that the
  regularizer and the policy disagree about which dims are nuisance. (On pil_control-B1:
  floor 0.045 ≈ observed 0.042; full-obs λ*≈0.005 vs LIDAR-only λ*≈15 → ~2800× apart →
  the full-obs penalty crushes goal-steering, the policy's load-bearing signal.)
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5b/tools/jacobian_penalty_collapse_surrogate.py --checkpoints '<best_a>,<best_b>,...' --labels '0.0,1.5,...' --demo <demos.hdf5> --output collapse.json [--num-samples 2000] [--num-lidar 64]`
- **Applicable when:** explaining WHY a stability/regularizer arm moved (or destroyed)
  a BC policy, or pre-screening whether a proposed Jacobian/sensitivity penalty would
  collapse a policy before paying for the training run. Imports the loader/region
  helpers from `jacobian_sensitivity_by_region.py` (keep both together). CPU-only.

### `density_behavior_clearance_analysis.py`
- **Description:** Per-density behavioral-modulation + collision-geometry read of a V5
  six-density eval dir (the `intensity_*/` `.npy` episode arrays). Per density reports
  forward/lateral/yaw command magnitude, command smoothness, path length & efficiency
  (split success vs failure), the active-obstacle count, and the closest center-to-center
  approach to the nearest obstacle (split success vs collision) + the fractional path
  position of the collision. The "density-blind controller" fingerprint = forward speed
  ~flat across density, path efficiency ~flat (straight paths), and success-episode
  closest-approach clearance collapsing toward a constant collision distance. (On
  d08-B1: fwd 0.85→0.78 while obstacles 9→144; success clearance 3.21 m→0.95 m; collision
  distance pinned ~0.59 m at every density.)
- **Usage:** `python autoresearch_round5b/tools/density_behavior_clearance_analysis.py
  --eval-dir <.../eval/seed_1/density> --output behav.json [--success-radius 0.6] [--pad-thresh -999]`
- **Applicable when:** explaining a density-sweep success curve MECHANISTICALLY for any
  paradigm — does the policy adapt to clutter or run a fixed control law? **SCHEMA
  DEPENDENCY:** the per-`intensity_*` `.npy` arrays (commands/trajectories/
  obstacle_positions/goal_positions) and a large-negative obstacle padding sentinel.
- **ROBUSTNESS FIX (2026-06-29, pil_control-B1):** an incomplete eval dir (a density
  subdir with no `commands.npy`, e.g. the B0 `control_v3` eval's missing `intensity_0_04`)
  used to crash the loop with `FileNotFoundError`. The tool now **skips** such density dirs
  with a printed note and continues (additive guard, behavior otherwise unchanged).

### `pointnet_head_density_sensitivity_probe.py`
- **Description:** Architectural density-sensitivity probe for a trained PointNet
  set-encoder LIDAR head (`architecture_type=="pointnet_set"`, d08-family). CPU-restores
  the GPU-sharded BC checkpoint to host numpy (construct_restore_args +
  RestoreArgs(restore_type=np.ndarray); these BC checkpoints carry NO normalizer → eval
  uses identity norm → head sees RAW lidar) and re-implements the forward from the
  restored weights. Three probes: P1 max-pool attribution (which beams win the 128
  descriptor channels, by range — free-space vs nearest obstacle); P2 input-gradient
  |d(forward velocity)/d(beam)| by obstacle-proximity rank on real obs; P3 clutter
  saturation (single obstacle approaching head-on; nearest fixed + add N surround). A
  flat P3 response = density-invariant output = the §12.8 "density-invariant by
  construction" bias confirmed as the OOD-failure mechanism. (On d08-B1: 61.6% of
  descriptor channels won by free beams; vx sensitivity confined to nearest ~1-4 beams;
  vx bit-invariant to 0→32 surrounding obstacles.)
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5b/tools/pointnet_head_density_sensitivity_probe.py
  --checkpoint <.../checkpoints/best> --hdf5 <demos.hdf5> --output probe.json
  [--n-obs 600] [--goal-dim 2] [--n-beams 64]`
- **Applicable when:** explaining at the architecture level WHY a set-pool / permutation-
  invariant LIDAR head helps or hurts OOD-density generalization. **Hardcodes the
  pointnet_set forward shapes** (head Dense_0 2→64, Dense_1 64→128, descriptor 256→128;
  core 512/256/128 Swish; tanh·scale (.75,.6,1.2)/(.75,0,0)); adjust for other heads.
  The CPU host-numpy restore recipe is reusable for ANY GPU-sharded navigation checkpoint
  on a login node. CPU-only.

### `attention_head_steering_probe.py`
- **Description:** Architecture-level mechanism probe for a trained LIDAR-ATTENTION
  control student (`architecture_type=="lidar_attention"`, `LIDARAttentionControlNetwork`;
  d08/d09 family). Promoted from the d08-B2 analysis. Four probes, decomposed by ACTION
  CHANNEL: (A) extracts the 64 per-beam sigmoid attention weights (the unpooled slice fed
  to the core MLP) and reports their angular profile — corr(attn, beam range), near vs far
  proximity-rank attention, and a `polarity` label (attend_occupied vs attend_free; NOTE
  this polarity is seed-dependent and BOTH can generalize — the load-bearing thing is that
  per-beam structure is preserved, not the sign); (B) per-OUTPUT region Jacobian
  ||d(vx|vy|vyaw)/d(goal|lidar|prevact)||_F — which channel does LIDAR drive; (C)
  proximity-binned LIDAR→yaw vs LIDAR→vx Jacobian (steep rise as obstacles approach =
  angular-resolution-preserving, proximity-scaled steering); (D) synthetic speed probe
  (head-on approach + clutter saturation) with a `speed_blind` flag. (On d08-B2: every seed
  `speed_blind=true` (vx pinned ~0.75), LIDAR→yaw 4–5× LIDAR→vx, near/far yaw ratio 69–292×
  → the head wins on STEERING off preserved per-beam structure, NOT speed-caution.)
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5b/tools/attention_head_steering_probe.py
  --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output probe.json
  [--num-samples 600] [--num-lidar 64] [--goal-dim 2] [--seed 0]`
- **Applicable when:** explaining HOW a `lidar_attention` control student handles
  obstacle-density / OOD generalization — speed-caution vs steering vs goal-dominated, and
  whether the per-beam angular structure is preserved and proximity-scaled. Complements
  `pointnet_head_density_sensitivity_probe.py` (set-pool heads) and
  `jacobian_sensitivity_by_region.py` (full-action region Jacobian; this tool adds per-output
  decomposition + attention-weight extraction + the synthetic speed probe). For other heads
  the forward / attention slice must be re-implemented. CPU-only.

### `lidar_head_steering_probe.py`
- **Description:** GENERALIZATION of `attention_head_steering_probe.py` to BOTH d08-family
  non-pooling heads — `architecture_type` in {`lidar_attention` (LIDARAttentionControlNetwork),
  `lidar_circular_cnn` (LIDARCircularCNNControlNetwork), `lidar_dilated_circular_cnn`
  (LIDARDilatedCircularCNNControlNetwork — d08-B4 WaveNet-dilated GLOBAL RF=127, added by the
  d08-B4 mechanism-analyzer; class defaults conv_features=32/kernel=3/dilations={1,2,4,8,16,32})}.
  All expose a 64-D UNPOOLED per-beam
  channel at the SAME fused offset (attention weights / circular-conv profile), so the four probes
  are head-agnostic and the SAME tool compares the two heads directly: (A) per-beam-channel angular
  structure (corr with beam range, near/far), (B) per-output (vx/vy/vyaw) region Jacobian, (C)
  proximity-binned LIDAR→yaw vs LIDAR→vx (near/far ratio = equivariance signature), (D) synthetic
  speed/clutter (speed-blind flag). Promoted from d08-B3: on B2-vs-B3 it showed the circular CNN's
  per-beam channel is angularly UNINFORMATIVE (corr 0.05 vs attention's 0.83) and proximity-scaling
  is ABSENT (near/far yaw 2.5× vs 254×), LIDAR→yaw 7× weaker — at matched BC val loss — so GLOBAL
  attention mixing (not local structure-preservation) is the load-bearing operator.
- **Usage:** `PYTHONPATH=<worktree>/src JAX_PLATFORMS=cpu python autoresearch_round5b/tools/lidar_head_steering_probe.py
  --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output out.json [--num-samples 600]
  [--num-lidar 64] [--goal-dim 2] [--seed 0]` — `build()` dispatches on `best_info.json`'s
  `architecture_type`. Run once per head/seed and compare JSONs.
- **Applicable when:** characterizing HOW any `lidar_attention` OR `lidar_circular_cnn` control
  student handles obstacle-density / OOD generalization, or comparing two such heads on the same
  fused contract. Supersedes `attention_head_steering_probe.py` (kept for back-compat). For a NEW
  head, add a branch in `build()` if its fused per-beam slot is at the same offset. CPU-only.

### `lidar_head_receptive_field_probe.py`
- **Description:** GLOBAL-vs-LOCAL beam-mixing probe for non-pooling LIDAR heads (d08/d09;
  `lidar_attention` / `lidar_circular_cnn` / `lidar_dilated_circular_cnn`, via the shared
  `build()` in `lidar_head_steering_probe.py`). For each checkpoint computes the per-beam-channel
  receptive field J[i,j]=d(profile_i)/d(lidar_j) over demo obs and reports the ring-distance
  influence SPREAD, the fraction of influence mass within ±`--rf` beams, and the LIDAR→vyaw
  influence map (mean/max); optional N-panel |J_profile| heatmap. A LOCAL conv confines ~100% of
  mass within its receptive field (small spread, diagonal-band heatmap); attention's content-based
  mixing places mass globally (large spread, vertical-stripe heatmap). Promoted from d08-B3: B2
  attention spread 16.1 beams / 19% mass within ±6 (global) vs B3 circular-CNN spread 2.8 / 100%
  within ±6 (strict ±6 diagonal band) → the circular conv is structurally incapable of an all-beam
  representation; pins GLOBAL all-beam mixing as load-bearing.
- **Usage:** `PYTHONPATH=<worktree>/src JAX_PLATFORMS=cpu python autoresearch_round5b/tools/lidar_head_receptive_field_probe.py
  --checkpoint label=<.../checkpoints/best> [--checkpoint label2=... ] --demo <demos.hdf5>
  --output out.json [--plot rf.png] [--num-samples 200] [--rf 6]`. Imports `build()`/`restore()`
  from `lidar_head_steering_probe.py` — keep both tools together. ~1–3 min per checkpoint at 200
  samples (CPU); use `--num-samples 60` for a quick read.
- **Applicable when:** testing whether a beam-mixing head mixes information GLOBALLY or LOCALLY —
  e.g. to VERIFY a proposed global-but-non-attention mixer (MLP-Mixer over beams, dilated/deep
  circular CNN) is actually global before attributing a result to globality vs locality, or to
  isolate "global mixing" from "attention specifically." CPU-only. **d08-B4 use (2026-06-30):**
  confirmed all 3 trained dilated-CNN seeds GLOBAL (spread 15.5–22.2, 6–21% mass within ±6,
  comparable to B2 attention 16.1; vs B3 local 2.8 / 100%) — passing the mandatory RF-globality gate.

### `lidar_noise_footprint_analysis.py`
- **Description:** Mechanism probe for a fixed-level LIDAR OBSERVATION perturbation
  (additive noise / dropout / quantization / masking) on a V5 six-density eval dir.
  Reconstructs the clean 64-beam 360-deg LIDAR from the eval episode GEOMETRY
  (ray-circle vs active obstacles + room walls; the policy's saved obs/heading are NOT
  needed — beam-value distributions are heading-invariant under full-360 sampling), then
  quantifies the perturbation's footprint vs the geometric feature scales that separate
  adjacent density bands. Reports (A) clean per-density scan stats (mean beam, frac beams
  <3m clutter, frac <1m, median nearest-obstacle range); (B) the noise footprint — does
  adding sigma to the TRAIN-density scans raise the clutter index toward a denser clean
  band (band-limited augmentation) or leave it unchanged (range-precision perturbation);
  and the crux line: sigma-in-meters vs the inter-density mean-range step. (On pure_rl-B1:
  sigma=0.05=0.5 m left clutter unchanged 0.080->0.080 -> band-limited augmentation
  REFUTED, and EQUALLED the d0.12->d0.16 mean-range step 0.51 m -> the noise erases the
  very signal separating the OOD bands; explains the sign-stable +7.7/-9.7 d0.12/d0.16
  trade as one density-blind commit threshold.)
- **Usage:** `python autoresearch_round5b/tools/lidar_noise_footprint_analysis.py
  --eval-dir <.../eval/seed_1/density> [<.../seed_2/density> ...] --sigma 0.05
  --train-density 0_04 --output footprint.json` (pass multiple --eval-dir dirs to pool
  seeds; `--num-beams/--obs-radius/--max-range/--wall/--pad-thresh` configurable).
- **Applicable when:** explaining WHY a fixed-level LIDAR obs-perturbation moved a
  density-sweep success curve (helped one band, hurt another) for ANY paradigm whose eval
  writes the per-`intensity_*` `.npy` episode arrays. **SCHEMA DEPENDENCY:** the
  intensity_<d>/ `.npy` arrays (commands/trajectories/obstacle_positions/goal_positions)
  + a large-negative obstacle padding sentinel. Assumes circle obstacles (radius
  `--obs-radius`); the clean-LIDAR reconstruction (heading-free statistics) is reusable
  for any covariate-shift question read off geometry rather than the saved obs.

### `consistency_penalty_lidar_sensitivity_probe.py`
- **Description:** Mechanism probe for a LIDAR observation-CONSISTENCY / density-invariance
  penalty on a plain-MLP BC student (`architecture_type=="mlp"`, `StudentPolicyNetwork`;
  d09 family). Promoted from d09-B1. Given a set of trained checkpoints (control λ=0 +
  treatment λ>0, several seeds each), it CPU-restores each (Orbax SingleDeviceSharding) and
  reports per output channel (vx/vy/vyaw): (1) CONSISTENCY MSE — replays the LIDAR density-shift
  augmentation and measures MSE(π(clean), π(aug)) (did the invariance objective take?); (2)
  LIDAR→command input-Jacobian gain ||d(action_ch)/d(lidar)||_F (did the penalty lower LIDAR
  sensitivity = a denoised controller?); (3) GOAL→command gain as a SPECIFICITY control (is the
  reduction LIDAR-specific or a global gain drop?). The "LIDAR denoiser not OOD-competence lift"
  fingerprint = consistency MSE collapses AND LIDAR-Jacobian drops (esp. steering) WHILE goal-gain
  is preserved. (On d09-B1: consistency MSE B/A=0.26, LIDAR vyaw gain 2.20→1.07, goal-vyaw B/A=0.92
  → the λ=1.0 penalty halves LIDAR steering sensitivity, keeps goal-following → density-blind
  denoiser, explaining the freeze-elimination-only composite win.)
- **Usage:** `python autoresearch_round5b/tools/consistency_penalty_lidar_sensitivity_probe.py
  --checkpoints '<bestA1>,<bestA2>,...,<bestB1>,...' --labels 'A:1,A:2,A:3,B:1,B:2,B:3'
  --demo <demos.hdf5> --src <worktree>/src --output cons.json
  [--obs-dim 66 --lidar-start 2 --lidar-dim 64 --goal-dim 2 --hidden-sizes 512,256,128
  --aug-p-low 0.1 --aug-p-high 0.3 --aug-jitter-std 0.02 --num-aug 8 --num-samples 500]`
- **Applicable when:** explaining WHY a LIDAR observation-consistency / density-invariance /
  augmentation-consistency penalty moved a BC density-sweep — real perception-competence change
  vs LIDAR desensitizer. The LIDAR density-shift augmentation is INLINED (self-contained; matches
  the standard occlude/clear/jitter recipe) — adjust the aug knobs for other perturbations. Handles
  the plain `StudentPolicyNetwork` MLP; `jacobian_sensitivity_by_region.py` is the sibling for
  `lidar_attention` heads. Pair with `freeze_oscillation_failure_probe.py` +
  `density_behavior_clearance_analysis.py`. CPU-only (JAX_PLATFORMS=cpu).

### `cross_seed_behavioral_dispersion.py`
- **Description:** Cross-seed behavioral-DISPERSION probe for a paired multi-seed V5 density
  sweep. Promoted from d09-B1. For the recurring "is the treatment a real lift or just a
  VARIANCE REDUCER?" situation, it localizes where the variance reduction lives: (1) CROSS-SEED
  dispersion — std across seeds of each per-density behavioral mean (forward / |yaw| / command
  smoothness / path efficiency); low B/A = a more reproducible learned control law; (2) WITHIN-
  density per-episode spread — if NOT reduced while (1) is, the effect is seed/training-level
  (a reproducible attractor), not per-rollout uniformity; (3) per-seed fingerprint table (control-
  law shape shift). (On d09-B1: cross-seed B/A 0.26–0.42 (much tighter) but per-episode spread B/A
  ~1.0 except smoothness → the λ penalty pins the control law across seeds, not each rollout.)
- **Usage:** `python autoresearch_round5b/tools/cross_seed_behavioral_dispersion.py
  --eval-root <.../eval> --arms A,B --seeds 1,2,3 --output xseed.json
  [--seed-tmpl seed_{s} --densities 0_01,...,0_16 --success-radius 0.6]`
- **Applicable when:** ANY paired multi-seed density-sweep (esp. paradigm-discovery / "totally new"
  streams) whose treatment win is suspiciously low-variance — separate a competence lift from a
  variance reducer. **SCHEMA DEPENDENCY:** the per-`intensity_*` `.npy` arrays
  (commands/trajectories/goal_positions). Pair with `freeze_oscillation_failure_probe.py` to then
  attribute the success delta to freeze-vs-collision. CPU-only, seconds.

### `cross_stream_control_mechanism_contrast.py`
- **Description:** Two-arm control-MECHANISM contrast for V5 six-density eval dirs. Promoted from
  d06-B1. For the recurring d06/d07 hybrid question "two policies reach the SAME composite-level
  outcome (e.g. both crack the δ=0.16 ceiling with the same curve-rotation) — is it the SAME
  control mechanism?" it puts two arms side-by-side, seed-poolable: (A) per-density failure-mode
  decomposition (success/collision/timeout/fall) and (B) success-episode control signature (planar
  speed, |vyaw|, signed vx) + densest/sparsest modulation ratios. Distinguishes "fast, no-brake"
  (timeout≈0, collision-capped, high speed) from "slow, braked" (rising timeout, collision-reduced,
  lower speed = collision→timeout caution dial). (On d06 vs privileged_rl-B1: same 0.16 lift but
  d06 timeout≈0 / speed ~1.49 / collision 25% vs privRL-B1 timeout 6.3% / speed ~1.21 / collision
  18%; success-only yaw modulation near-identical → the differentiator is speed + failure mode, not
  success-path turn rate.)
- **Usage:** `python autoresearch_round5b/tools/cross_stream_control_mechanism_contrast.py
  --arm-a-name <n> --arm-a-dir <.../seed_1/density> [<.../seed_2/density> ...]
  --arm-b-name <n> --arm-b-dir <...> [--densities 0_01,...,0_16 --ep-len 3000 --output c.json]`
  (pass multiple --arm-*-dir paths to pool seeds).
- **Applicable when:** comparing a hybrid/candidate against the paradigm it transfers from (or two
  streams that hit the same composite via different routes) and you need to know whether the control
  mechanism is shared or distinct — informs whether they are COMPLEMENTARY (combine in a later batch)
  or redundant. **SCHEMA DEPENDENCY:** per-`intensity_*` `metrics.json` (collision/timeout/fall_rate)
  + `commands.npy`/`steps_to_goal.npy`. Complements `freeze_oscillation_failure_probe.py` (single-arm
  failure classifier) and `density_behavior_clearance_analysis.py` (single-arm). CPU-only, seconds.

### `actor_val_divergence_checkpoint_probe.py`
- **Description:** Offline-RL (IQL/AWR/CQL) training-quality + checkpoint-selection
  confound probe. Per seed/arm reports the actor `val_loss_smooth` init/min/final, whether
  it ever beat init, `best_step`, and the val loss at queried steps (so you can read how
  degraded the eval-loaded checkpoint was vs the 'best'), flags DIVERGED seeds, and raises
  a MATCHED-STEP warning if seeds were checkpointed/eval'd at different steps. (On
  offline_rl-B1: all 3 seeds DIVERGED — seed_1 min 15.79@10k → 52.98@150k (+235%), seeds 2,3
  never beat init (best_step=0); the 68.11 outlier was the only seed read at a converged
  checkpoint → the per-seed composite spread is largely a checkpoint artifact stacked on an
  actor-training failure.)
- **Usage:** `python autoresearch_round5b/tools/actor_val_divergence_checkpoint_probe.py
  --train-glob '<.../seed_{seed}/iql_*>' --seeds 1,2,3 --steps 10000,150000,200000
  --output divergence.json`
- **Applicable when:** explaining seed-to-seed variance / a flat composite for any offline_rl
  experiment — BEFORE trusting a per-seed composite, confirm the actor trained (val
  converged, not diverged) and that all seeds were read at a comparable checkpoint step.
  **SCHEMA DEPENDENCY:** the offline_rl IQL `training_progress.json` (`step`,
  `val_loss_smooth`, optional value curves) + `training_summary.json`
  (`training_results.{best_step,best_val_loss_smooth,actual_steps_trained}`). CPU-only.

### `iql_critic_bootstrap_divergence_probe.py`
- **Description:** Offline-RL (IQL/AWR/CQL) CRITIC/VALUE-side bootstrap-divergence gate —
  the value-side complement to `actor_val_divergence_checkpoint_probe.py` (actor gate). Per
  seed it flags a Q-value runaway from `q_mean`/`val_q_loss`: reports |q_mean|max, post-warmup
  sign-flip count, max step-to-step |Δq_mean|, max val_q_loss (critic TD-fit), and a
  CRITIC-DIVERGED verdict that distinguishes a THRASHING critic (sign-flips / TD spikes) from a
  high-but-STABLE plateau (which can still yield a usable transient actor checkpoint). (On
  offline_rl-B2 + B1: ALL B1 seeds + B2 are CRITIC-DIVERGED — q_mean blows to ~254-489 with
  val_q_loss spiking >1000; B1-s1 alone is 'high-stable' (0 flips), which is exactly why its
  actor caught one clean step-10k checkpoint → 68.11. Showed the B2 actor-only stabilization
  package targeted the wrong component.)
- **Usage:** `python autoresearch_round5b/tools/iql_critic_bootstrap_divergence_probe.py
  --train-glob '<.../seed_{seed}/iql_*>' --seeds 1,2,3 [--physical-band 30] [--warmup-step 10000]
  [--td-spike 200] --output critic_div.json [--plot critic_div.png]`
- **Applicable when:** diagnosing WHY an offline_rl run failed to converge / produced a flat
  or diverged-band composite, and you must attribute it to the CRITIC (value bootstrap) vs the
  ACTOR. Run alongside `actor_val_divergence_checkpoint_probe.py`: if the critic is flagged
  DIVERGED, actor-side regularization will NOT help — the fix is value-side (critic LR drop,
  Q/V gradient clip, slower target/Polyak, CQL conservatism, or a narrower/attention-regularized
  value net). Also the re-convergence gate after any value-side fix. **SCHEMA DEPENDENCY:** the
  offline_rl IQL `training_progress.json` (`step`, `q_mean`, optional `v_mean`/`val_q_loss`).
  CPU-only, seconds.

### `freeze_oscillation_failure_probe.py`
- **Description:** Per-episode FAILURE-MODE classifier for a V5 six-density eval dir —
  separates the FREEZE/STALL/OSCILLATE (non-commit / timeout) failure from collide-at-speed,
  and splits frozen episodes into open-space vs stuck-on-obstacle. Per density/group reports
  stall fraction (|v_fwd|<--stall), frozen-tail fraction, yaw sign-flip rate (oscillation),
  forward speed, |vyaw|, path straightness, and final distance-to-obstacle. (On offline_rl-B1:
  high-density failures dominated by open-space freezing — 28.0% of episodes @0.16, total
  frozen 45.7% — with failure forward speed ~0.25-0.33 vs success ~0.77-0.81 and a 6-9× yaw-flip
  gap → the §12.3 expert-data OOD / §13.6 indecision freeze, NOT collide-at-speed.)
- **Usage:** `python autoresearch_round5b/tools/freeze_oscillation_failure_probe.py
  --eval-dir <.../eval/seed_1/density> [<.../seed_2/density> ...] --densities 0_08,0_12,0_16
  --output freeze.json` (pass multiple --eval-dir to pool seeds;
  `--stall/--frozen-disp/--frozen-window/--frozen-frac/--near-obst/--obst-pad` configurable).
- **Applicable when:** explaining a high-density timeout/collision split MECHANISTICALLY for
  ANY paradigm — does the policy stall/oscillate (non-commit) or collide-at-speed? Complements
  `density_behavior_clearance_analysis.py` (which lumps all failures). **SCHEMA DEPENDENCY:**
  the per-`intensity_*` `.npy` episode arrays (commands/trajectories/obstacle_positions/
  steps_to_goal) + a large-negative obstacle padding sentinel. CPU-only.

### `cvae_latent_collapse_probe.py`
- **Description:** CVAE / distributional-head latent diagnostic — separates TRAIN-TIME
  posterior collapse from EVAL-TIME mode-averaging in two passes. (1) Runs the train-only
  encoder over (obs, GT-target) pairs → per-latent-dim KL(q‖N(0,I)), active-unit count, and a
  near-obstacle vs open split (KL→0 ⇒ dead latent / training-side fix; appreciable KL ⇒
  learned latent, look downstream). (2) Decodes at z=0 (prior mean = what the unified evaluator
  invokes) and at K prior samples z∼N(0,I) → whether the decoder uses z (per-input output std),
  whether z=0 equals the mean-over-samples (committed path == conditional mean ⇒ mode-averaging
  reproduced), and the fraction of inputs with genuine sign-spanning bimodality on a chosen
  lateral coord. (On pil_trajectory-B1: KL 3.73 nats / 4-of-8 dims active / NOT collapsed, yet
  z0 == conditional mean and only ~12% bimodal → the failure is eval-side + downstream of the
  head, not training-time collapse.)
- **Usage:** `python autoresearch_round5b/tools/cvae_latent_collapse_probe.py
  --ckpt <.../checkpoints/best> --dataset <obs+targets.hdf5> --output cvae_probe.json
  [--latent-dim 8 --obs-dim 66 --target-key trajectories --n-encoder 60000 --m-decode 2000
  --k-samples 64 --lateral-stride 2 --lateral-offset 1]` (CPU-only: set JAX_PLATFORMS=cpu).
- **Applicable when:** diagnosing ANY multimodal / distributional / CVAE policy-head experiment
  (e.g. a follow-up that adds free-bits or eval-side mode selection) — tells you whether to fix
  the head (training KL schedule), the inference (mode selection), or neither. **DEPENDENCY:**
  a flax module exposing `_core`/`_decode`/`encode` + `latent_dim` (the CVAE family in
  `student_policy_network.py`); orbax `best/` checkpoint; HDF5 with `observations` + target key.

## Data preparation

### `slice_obs_to_v3.py`
- **Description:** Slices V5 75D demos → V3 66D (drops the 9D action-history tail;
  `obs[:, :66]`). All non-`observations` keys copied verbatim.
- **Usage:** `python autoresearch_round5b/tools/slice_obs_to_v3.py` — input→output
  pairs are the hardcoded `PAIRS` list in the file; edit it for other bundles.
- **Applicable when:** producing 66D (no action-history) demos for a V3-arm /
  action-history-ablation training run.

### `slice_obs_to_hist1.py`
- **Description:** Slices V5 75D demos → 69D "previous-action-only"
  (`action_history_len=1`). NON-contiguous slice (the 9D block is oldest-first;
  keeps only `a_{t-1}`). Middle column of the {0,1,3} history sweep.
- **Usage:** `python autoresearch_round5b/tools/slice_obs_to_hist1.py` — `PAIRS`
  hardcoded; edit for other bundles. Eval the resulting 69D students with env
  `action_history_len=1`.
- **Applicable when:** producing 69D (k=1) demos for an action-history ablation.

### `collision_approach_command_probe.py`
- **Description:** Collision-GEOMETRY mechanism probe for V5 density-sweep evals. The
  companion `density_behavior_clearance_analysis.py` reports HOW CLOSE the policy gets;
  this reports what the control law DOES in the final approach before a failure. Detects
  each episode's termination step, classifies success/collision/timeout (collision =
  early freeze at clearance < `--coll-radius`), and reports per-class final-approach
  command stats (forward vx, lateral |vy|, yaw-rate var) + a braking ratio
  (last-10-step vx / 50-75-step-earlier vx; ~1.0 => no braking into impact) + the count
  of "straight-in" collisions (no yaw correction). Optional approach-speed-vs-impact plot.
  Built for d11-B1: established the pil_control collision-geometry failure (collisions
  drive in at 0.83 m/s, brake_ratio 1.147, vy dead, 100/209 with no yaw).
- **Usage:** `python autoresearch_round5b/tools/collision_approach_command_probe.py --eval-dir <.../eval OR .../eval/seed_K/density> [--eval-dir ... repeat per seed] [--densities 0.08,0.12,0.16] [--coll-radius 0.9] [--output out.json] [--plot approach.png]`. `--eval-dir` accepts a parent (auto-globs `seed_*/density/intensity_*`) or a single density dir.
- **Applicable when:** diagnosing whether a navigation policy executes evasive maneuvers
  (brake/strafe/turn) or drives a fixed control law into obstacles at high density.
  Schema dependency: the per-`intensity_*` `.npy` arrays (commands vx/vy/vyaw,
  trajectories, obstacle_positions, steps_to_goal) from `main.py evaluate`.

### `demo_expert_repertoire_probe.py`
- **Description:** Expert-demo action-repertoire probe for BC/PIL streams. A BC student
  can only reproduce behaviors present in its TARGETS; this tool tests whether a missing
  primitive (e.g. braking/strafing) is absent from the expert demos — the structural
  reason an input-side tuning knob (obs-noise) or any pure-BC hyperparameter can be
  inert. Samples N frames from a demo hdf5 and reports the expert action distribution
  (vx/vy/vyaw means, |.| percentiles, lateral-idle / braking fractions), whether the
  expert responds to local clutter (actions binned by closest-LIDAR-beam quintile +
  proximity-action correlations), and the LIDAR signal scale vs a candidate noise sigma.
  Built for d11-B1: showed the expert's vy is identically zero (100% idle) and vx is
  clutter-invariant (no braking, corr +0.02) — the root cause of the inert obs-noise knob.
- **Usage:** `python autoresearch_round5b/tools/demo_expert_repertoire_probe.py --demo <demos.hdf5> [--num-samples 200000] [--lidar-slice 2:66] [--noise-sigma 0.05] [--output out.json]`
- **Applicable when:** explaining a BC/PIL student's behavioral ceiling or an inert
  input-side tuning knob — test whether the behavior the knob was meant to induce exists
  in the expert targets at all. Generalizes to any demo hdf5 with `observations`+`actions`.
- **PERF NOTE (2026-06-30, d07-B3 initial-analyzer):** at `--num-samples 100000-200000` on
  a ~1.2GB demo hdf5 (9.26M frames) this tool exceeded a 560s CPU timeout — it loads the
  full arrays before sampling. Workaround that worked: a ~15-line scratchpad strided-read
  (`h5py`, `actions[::step]` / `observations[::step,2:66]`, `step=N//150000`) reproduces
  the vy/vx-by-nearest-beam-quintile read in <60s without the full load. Consider adding a
  strided/chunked sampler to the tool for large bundles.

### `failure_mode_rotation_analysis.py`
- **Description:** Per-density FAILURE-MODE decomposition (success / collision / timeout /
  fall) + raw NAVIGATION-LAW fingerprint (forward speed, stop-fraction, yaw activity,
  signed clearance margin) for a candidate density-sweep eval, optionally diffed against an
  anchor eval (prints per-density rotation Δsucc/Δcoll/Δtout). `success_rate` alone cannot
  tell "fewer collisions" from "more timeouts"; this surfaces the metrics.json
  collision_rate/timeout_rate (fractions, ×100) per density and adds the behavioral law
  that drives them. Built for privileged_rl-B1: showed the "curve rotation" was a single
  collision→timeout caution dial (B0 never times out; B1 trades 0.16 collisions 35→18 for a
  big win but adds mid-band timeouts for a uniform loss). Auto-averages across `seed_*`
  subdirs; handles `density/intensity_<D>` and `intensity_<D>` layouts; per-episode success
  = trajectory-min-dist-to-goal < goal_radius (matches metrics success_rate exactly).
- **Usage:** `python autoresearch_round5b/tools/failure_mode_rotation_analysis.py --eval-dir <cand_eval> [--anchor-dir <anchor_eval>] --output <out.json> [--no-behavior] [--goal-radius 0.5]`
- **Applicable when:** diagnosing any density-sweep result whose composite is flat/ambiguous
  or "rotated", or any candidate-vs-anchor behavioral comparison — especially to test a
  collision↔timeout (caution) trade hypothesis. **SCHEMA:** V5 unified-eval `metrics.json`
  (success/collision/timeout as FRACTIONS). For the offline_rl/pil `evaluation_results.json`
  (percent) schema, extend `_load_metrics`. Behavior pass needs materialized raw `.npy`
  (skipped gracefully if they are git-LFS pointers / absent — use `--no-behavior`).

### `braking_primitive_approach_probe.py`
- **Description:** Tests whether a navigation policy has a BRAKING/CAUTION primitive or
  runs a fixed brakeless "commit law". Per density it reports (A) a BRAKE RATIO =
  mean realized speed when an obstacle is near (<1 m) / when far (>3 m) plus the
  proximity↔speed correlation (>1 / corr≥0 ⇒ density-blind, plows forward; <1 / corr>0
  ⇒ slows on approach), and (B) a PRE-EVENT DECEL RATIO at each episode's closest-approach
  point = final-speed(<0.2 s before contact)/approach-speed(0.6–1 s before), split by
  collision vs success, with the success/collision tightest-gap clearance. Built for
  d10-B1 mechanism analysis: showed pure_rl PPO never decelerates before contact (decel
  ratio >1 in all seeds/outcomes) — high-density success is gap-geometry luck, not caution,
  which is why entropy/obs-noise levers can't crack the δ=0.16 ceiling.
- **Usage:** `python autoresearch_round5b/tools/braking_primitive_approach_probe.py
  --eval-dir <seed>/density --densities 0.12,0.16 --output bp.json [--densities all]
  [--near 1.0 --far 3.0 --collision-clr 0.66 --ctrl-dt 0.02]`
- **Applicable when:** diagnosing WHY a density-sweep success curve plateaus/collapses at
  high density for ANY paradigm — distinguishes a brakeless density-blind commit law (which
  exploration-only levers like entropy or obs-noise cannot fix) from a caution-capable
  policy, and quantifies the braking primitive that an explicit clearance/brake reward (d06 /
  pure_rl-B2 lever) or structural perception (d08) would need to install. **SCHEMA:** the
  per-`intensity_*` `.npy` arrays (commands/trajectories/obstacle_positions/goal_positions).

### `braking_onset_horizon_probe.py`
- **Description:** Reaction-HORIZON geometry probe — the companion to
  `braking_primitive_approach_probe.py` (decel-ratio) and
  `collision_approach_command_probe.py` (final-approach commands). Splits episodes
  by termination cohort (success/collision/timeout) and density, and reports the
  braking-ONSET clearance (nearest-obstacle distance at the step the forward cmd first
  brakes), clearance-at-impact, obstacle crowding (#<2m, #<R), max angular escape gap
  (boxed-in detector), obstacle NN spacing, collision rate, and the fraction of
  collisions where the brake fires at all. The diagnostic: a REACTIVE (in-range,
  d_safe-gated) brake shows a FLAT, density-invariant collision-cohort onset pinned at
  the gate radius while collision rate climbs — vs an ANTICIPATORY mechanism whose onset
  scales with clearance. Built for pure_rl-B2: collision-cohort onset flat at ~1.1m=d_safe
  across 0.04→0.16 while collisions go 2→31% and brake-fires-in-collision drops 83→53% —
  proving the velocity-dependent brake is structurally TOO LATE at δ=0.16 (needs longer
  effective horizon/anticipation, not a stronger in-range brake).
- **Usage:** `python autoresearch_round5b/tools/braking_onset_horizon_probe.py
  --eval-dir <seed1>/density,<seed2>/density,... --densities 0.04,0.08,0.12,0.16
  --output horizon.json [--plot horizon.png] [--coll-radius 0.9 --window 25
  --brake-thresh -0.05 --gap-radius 3.0 --spacing-radius 6.0 --sentinel 500]`
- **Applicable when:** explaining WHY a caution/braking reward or perception change helps
  at moderate density but not the densest cell — separating "brake absent/too weak" from
  "brake structurally TOO LATE (fixed reactive horizon outrun by the field)" for ANY V5
  stream. **SCHEMA:** the per-`intensity_*` `.npy` arrays (commands vx/vy/vyaw,
  trajectories, obstacle_positions with finite sentinel padding, default (1000,1000)).
  Cohort-split onset is the load-bearing read; pooled means mix cohorts and understate it.

### `bc_reweight_effectiveness_probe.py`
- **Description:** Data-side diagnostic (no training, no rollout) for a proximity /
  near-obstacle CONDITIONED BC LOSS-REWEIGHTING lever (`w_i = 1 + beta·p_i^gamma`,
  `p_i = 1 − clip(min(lidar),0,1)`, mean-normalized). Over the actual demo HDF5 it answers
  two questions: (1) DID THE LEVER BITE? — the mean-normalized weight spread (p99/p1) and the
  fraction of effective GRADIENT MASS actually shifted onto truly-near frames (weight
  over-representation); in a dense forest where ~all frames are "near," a closeness weight can
  over-represent the truly-near frames by only ~1.2× = too weak to matter. (2) IS THERE
  ANYTHING TO RECOVER? — the EXPERT action repertoire (vx / |vy| / |vyaw|) binned by
  nearest-obstacle proximity + a `verdict` block (yaw near/far ratio, vx near/far ratio,
  `expert_strafes` bool). A flat vx (no brake) + vy≡0 (no strafe) + a capped, lightly-modulated
  yaw means up-fitting near frames just re-fits a non-evasive repertoire. Promoted from d07-B2
  Turn 2: there p99/p1=2.28, near(<0.15) over-rep 1.20×, expert vy≡0, vx flat (0.640 vs 0.647),
  yaw near/far 1.45× capped at 0.75 → the reweighting lever was doubly bottlenecked.
- **Usage:** `python autoresearch_round5b/tools/bc_reweight_effectiveness_probe.py
  --hdf5 <demos.hdf5> --beta 3.0 --gamma 2.0 [--lidar-start 2 --lidar-dim 64
  --num-samples 200000 --near-thresholds 0.15,0.2,0.25 --seed 0] --output reweight.json`
- **Applicable when:** evaluating WHETHER a fixed-dataset input-conditioned BC loss-reweighting
  (or focal/balanced-BC) lever can plausibly move an OOD result BEFORE paying for the training
  run, or explaining post-hoc why it landed neutral — separating "lever too weak to bite" from
  "expert target has no recoverable primitive (yaw-only, no brake/strafe)." **SCHEMA:** forest BC
  HDF5 (`observations` (N,obs_dim) + `actions` (N,3=[vx,vy,vyaw])). CPU-only, seconds.

## Ops

### `upload_v5_demos_to_hf.py`
- **Description:** Publishes the V5 demo bundle (`v5_clean.hdf5`,
  `v5_clean_trajectory.hdf5`, scenarios + sidecars) to a Hugging Face dataset
  repo, auto-generating a README with provenance (git SHA, params).
- **Usage:** `python autoresearch_round5b/tools/upload_v5_demos_to_hf.py --repo-id <user>/playground-test-v5-demos [--private] [--revision <branch>]` (needs `hf auth login`).
- **Applicable when:** republishing a refreshed demo bundle after re-collection
  (see CLAUDE.md "Data download").

### `iql_critic_head_scale_and_discrimination_probe.py`
- **Description:** Parameter- + function-level mechanism probe for IQL/AWR critics,
  complementing `iql_critic_bootstrap_divergence_probe.py` (curve-only). Across
  checkpoints it tabulates the `q_out`/`v_out` head kernel Frobenius norms vs the
  fusion-layer norms and correlates ‖w_qout‖ with q_mean (localizes a value-scale
  leak to the output HEAD when OFN holds the penultimate feature at unit-norm). On
  a batch of real observations it then reports V/Q std ACROSS STATES and Q std
  ACROSS ACTIONS plus the advantage spread — flagging `BC-DEGENERATE` when the
  critic cannot rank actions (Q std across actions ≈ 0 ⇒ advantage ≈ 0 ⇒ AWR
  reduces to behaviour cloning). Built for offline_rl-B3, where the bootstrap
  probe passed a "high-but-stable" critic that was actually a state/action-blind
  constant. CPU-safe (metadata-driven restore_args + SingleDeviceSharding; plain
  orbax restore fails off-GPU).
- **Usage:** `python autoresearch_round5b/tools/iql_critic_head_scale_and_discrimination_probe.py
  --train-dir <.../iql_YYYYMMDD_HHMMSS> [--checkpoints best,step_100000,step_200000]
  [--obs-hdf5 <dataset.hdf5> --n-obs 2000] --output <out.json>` (run with the
  experiment's worktree `src` on PYTHONPATH so the OFN-aware critic/value modules
  import). Without `--obs-hdf5` it produces only the head-norm table.
- **Applicable when:** diagnosing any IQL/AWR offline-RL critic-stabilization
  experiment (offline_rl B1+) — to localize a value-scale leak to the output head
  AND to verify a "converged" critic produces an action-discriminating advantage
  (can beat BC) rather than collapsing to a constant. The action-discrimination
  check is the gate the bootstrap-divergence probe misses. SCHEMA: navigation IQL
  orbax checkpoints (`q_params/params/{q1,q2}/q_out`, `v_params/params/v_out`),
  `training_summary.json` for the network config, `training_progress.json` for q_mean.

<!-- NOTE (offline_rl-B4 initial-analyzer, 2026-06-30): iql_critic_head_scale_and_discrimination_probe.py
hardcodes `use_output_feature_norm=ofn` when constructing LIDARAttentionDoubleQNetwork/ValueNetwork.
Post-B3 nets (B4 dropped OFN, PopArt lives in the trainer so heads stay plain affine) no longer accept
that kwarg -> TypeError in the discrimination half (the head-norm table still runs). Workaround used: a
scratchpad copy with the kwarg removed. Suggest guarding it: only pass use_output_feature_norm when the
network signature accepts it (inspect fields / cfg.get('use_critic_output_norm', False) is False -> omit). -->

### `bc_overtraining_selectivity_sweep.py`
- **Description:** BC/PIL checkpoint-selection OVER-TRAINING diagnostic. Drives the
  inherited `mlp_student_jacobian_region_probe.py` across a checkpoint sweep (one
  subprocess call per checkpoint -> isolated JAX/checkpoint state), extracts per-step
  BC-MSE, global LIDAR Frobenius, region share, and the near/far PROXIMITY ratio +
  quintile vector, joins them to a user-supplied closed-loop composite-vs-step curve,
  and reports Pearson+Spearman correlations of (bc_mse, prox_ratio, lidar_fro) vs
  composite. Emits an OVER-TRAINING SELECTIVITY EROSION verdict when corr(bc_mse,
  composite) is non-negative (lower demo-MSE does NOT buy composite) AND corr(prox_ratio,
  composite) > 0 (composite follows near-obstacle LIDAR selectivity, which the low-LR
  late-training endgame erodes while it keeps adding FAR-field sensitivity to minimize
  BC-MSE). Promoted from pil_control-B2 Turn 2/3: there the seed_3 7-ckpt sweep showed
  BC-MSE monotone-down 0.0154->0.0123 while composite peaked at 100k(84.67) then fell to
  79.28@175k; corr(bc_mse,composite)=+0.49, corr(prox_ratio,composite)=+0.81,
  corr(lidar_fro,composite)=-0.33; prox_ratio peaks at the composite peak.
- **Usage:** `PYTHONPATH=<repo>/src JAX_PLATFORMS=cpu python autoresearch_round5b/tools/bc_overtraining_selectivity_sweep.py --checkpoints '<ck1>,<ck2>,...' --steps '25000,...,175000' --composites '81.44,...,79.28' --demo data/imitation/forest/v3_clean.hdf5 --output sweep.json [--probe <.../mlp_student_jacobian_region_probe.py>] [--num-samples 800] [--hidden 512,256,128] [--obs-dim 66] [--num-lidar 64] [--goal-dim 2]` (the `--probe` default resolves to the sibling tool in this same `tools/` dir; pass it explicitly only when running a scratchpad copy).
- **Applicable when:** deciding whether a BC/PIL (`pil_control` / `pil_trajectory` /
  privileged-distillation core-MLP) checkpoint-selection faces a BC-fit-vs-OOD divergence /
  over-training selectivity erosion -> i.e. whether closed-loop composite-select (not
  val-loss `best/` or final-step) is NECESSARY, and where the OOD plateau peaks. Pairs with
  `bc_early_stop_undertraining_probe.py` (its mirror image: under-training/early-stop side).

### `iql_popart_real_advantage_awr_probe.py`
- **Description:** Operational AWR-vs-BC diagnostic for PopArt / normalized-critic
  offline-RL (IQL/AWR). Built for offline_rl-B4 to correct a subtle trap: the
  head-scale/discrimination probe reports the advantage spread from RAW network
  outputs (normalized space), where it can look ~0 and be mis-read as "AWR == BC";
  but the trainer forms the AWR advantage in REAL un-normalized space
  (`q=σ_Q·q̂+μ_Q`, `v=σ_V·v̂+μ_V`) and `w=exp(temp·clip(q−v,0,5))`, so with PopArt
  σ O(10–60) a normalized adv std of 0.02 is a REAL adv std of ~0.7 that yields
  NON-uniform AWR weights — `weights_mean==1.0` is a normalization artifact, not a
  uniformity test. The tool (1) prints the PopArt σ/μ/ν trajectory across
  checkpoints next to the real q_mean curve and flags PopArt-THRASHING (σ pinned
  high / oscillating ⇒ ART chasing a non-stationary bootstrap target ⇒ real-scale
  critic instability), and (2) at real dataset (s,a) pairs un-normalizes Q/V with
  the checkpoint's PopArt stats, runs the EXACT AWR weight pipeline, and reports
  real adv mean/std, frac(adv>0), corr(Q,V) across states, AWR weight std/max, and
  the effective sample size ESS=(Σw)²/Σw². Verdict `AWR-DEVIATES-FROM-BC` when
  ESS < ess_frac·N. On B4-seed1: normalized adv std 0.024 but REAL 0.688, corr(Q,V)
  0.999, ESS 1322/4000 (33%) → AWR is reweighting on a thrashing/action-blind
  critic's NOISE (pushes composite 54.33 BELOW the clean-BC ceiling 62.28).
- **Usage:** `PYTHONPATH=<worktree>/src JAX_PLATFORMS=cpu python autoresearch_round5b/tools/iql_popart_real_advantage_awr_probe.py --train-dir <.../iql_YYYYMMDD_HHMMSS> --obs-hdf5 <trajectory_or_buffer.hdf5> [--eval-checkpoint best] [--checkpoints best,step_50000,...] [--n-obs 4000] [--ess-frac 0.8] --output awr.json`
- **Applicable when:** any PopArt / reward-normalized / value-normalized offline-RL
  AWR run where you must decide whether AWR genuinely collapsed to BC or is
  reweighting on a (possibly noisy/unstable) advantage — the check the normalized-
  space discrimination probe and the `weights_mean` metric both miss. Pairs with
  `iql_critic_bootstrap_divergence_probe.py` (curve thrashing) and
  `iql_critic_head_scale_and_discrimination_probe.py` (head-norm + action-blindness).
  SCHEMA: navigation IQL with LIDAR-attention critic/value nets, PopArt stats under
  the checkpoint `popart` key, AWR params in training_summary.json. Derives training
  actions from the trajectory HDF5 (waypoint-0 velocity) or reads an `actions` field.

### `trajectory_head_tracker_cascade_probe.py`
- **Description:** pil_trajectory head→tracker cascade decomposition. Loads a
  candidate waypoint HEAD (`TrajectoryPolicyNetwork`) + learned holonomic TRACKER
  (`LearnedTrackerNetwork`) and, optionally, a reference head+tracker, then over
  sampled demo states reports (a) the head's emitted near-term waypoint GEOMETRY
  (forward-x vs lateral-y), (b) a **2×2 head×tracker swap of mean commanded vx** that
  attributes any vx difference to the head vs the tracker, and (c) **LIDAR-proximity
  gating** (expert vx / cascade vx / head forward-reach by nearest-LIDAR quintile,
  detecting inverted brake gating e.g. "slowest in open space"). CPU-restores
  GPU-saved Orbax checkpoints via SingleDeviceSharding partial-restore.
- **Usage:** `PYTHONPATH=<pil_trajectory_worktree>/src:<tools> JAX_PLATFORMS=cpu
  python autoresearch_round5b/tools/trajectory_head_tracker_cascade_probe.py
  --head <cand_head/checkpoints/best> --tracker <cand_tracker/checkpoints/best>
  --demo <v5_*.hdf5> --output out.json
  [--ref-head <ref_head/best>] [--ref-tracker <ref_tracker/best>]
  [--num-samples 20000] [--obs-dim 66] [--horizon 10] [--trajectory-scale 5.0]`
- **Applicable when:** a pil_trajectory batch's composite moved and you must decide
  whether the retrained HEAD (waypoint geometry) or the retrained TRACKER (velocity
  map) caused it — the 2×2 swap is a one-shot attribution. Built for pil_trajectory-B3
  (APF strafe+brake head re-projected lateral evasion into low/negative-forward
  body-frame waypoints; swap showed vx was tracker-invariant → head-driven forward
  collapse, composite 8.06). **DEPENDENCY:** `learned_tracker_network.py` +
  `student_policy_network.TrajectoryPolicyNetwork` are pil_trajectory-B2+ worktree
  artifacts (NOT in main-tree `src/`) — run with a pil_trajectory worktree's `src/` on
  PYTHONPATH. Demo HDF5 must carry observations/actions/robot_headings/robot_positions/
  episode_starts (collect_demos_vmap v5 schema).

### `approach_speed_density_adaptivity_probe.py`
- **Description:** Frame-robust approach-SPEED / density-adaptivity probe. Uses actual
  planar speed from trajectory finite-differences (ctrl_dt), NOT body-frame commands —
  avoids the sign-convention hazard that breaks `collision_approach_command_probe.py`'s
  forward-positive `brake_ratio` on streams that emit negative body-frame vx (e.g.
  pure_rl-B3). Per cohort x density x arm reports cruise / entry / approach speed, approach
  deceleration, and speed at brake onset, plus a success-cohort entry-speed-vs-density line
  (the "commit law": flat => density-blind; falling => density-adaptive).
- **Usage:** `python autoresearch_round5b/tools/approach_speed_density_adaptivity_probe.py
  --eval-dir <B3/eval>,<B2/eval> --arm-name B3,B2 --densities 0.04,0.08,0.12,0.16 [--output out.json]`
- **Applicable when:** deciding whether a caution/braking/anticipation reward or obs change
  failed at the densest cell because the policy "slows too late" vs "never slows (density-blind
  commit)" — i.e. whether the ceiling is timing or deceleration/geometry. Built for
  pure_rl-B3: showed the robot cruises ~1.5 m/s into obstacles with ~0 approach decel and only
  a 0.067 m/s (vs B2 0.020) density-scaled entry-speed drop => geometry/deceleration bound.
  Schema: `main.py evaluate` per-`intensity_*` npy (trajectories, commands, obstacle_positions).

### `escape_gap_goal_pursuit_bias_probe.py`
- **Description:** R3 cross-stream "ceiling" diagnostic for the high-density COLLISION cohort.
  (A) LATERAL-ESCAPE GEOMETRY: free corridor width (nn spacing − 2·obs_radius) vs robot
  diameter, and the fraction of collisions in sub-robot-width corridors (genuine box-in no
  primitive fixes). (B) GOAL-PURSUIT-BIAS: at the conflict state, robot MOTION bearing vs the
  GOAL bearing and vs the max-angular-ESCAPE-gap bearing — small-vs-goal + large-vs-escape =>
  the policy drives at the goal and ignores the open gap (density-blind goal-pursuit commit).
  Two-arm comparison isolates whether an intervention changed the steering-under-conflict law.
- **Usage:** `python autoresearch_round5b/tools/escape_gap_goal_pursuit_bias_probe.py
  --eval-dir <cand/eval>,<ctrl/eval> --arm-name cand,ctrl --density 0.16 [--output out.json]`
- **Applicable when:** establishing whether a stream's densest-cell ceiling is genuine geometry
  (sub-robot-width corridors) and/or a density-blind goal-pursuit commit law — i.e. whether the
  remaining lever is perception/critic rather than reward. Built for pure_rl-B3: ~46% of
  delta0.16 collisions in <0.6 m corridors, motion ~26° off goal but ~129° off a ~169° open
  escape gap, IDENTICAL under B3 (TTC) and B2 (fixed) => reward on the braking primitive does
  not touch steering. Needs `goal_positions.npy` in each `intensity_*` dir (standard V5 schema).

### `collision_approach_speed_discriminator.py`
- **Description:** Decides whether a COLLISION-DOMINATED high-density residual (0% timeout) is
  (A) SPEED/BRAKE-addressable — the policy collides because it approaches the contact FAST and
  fails to decelerate, succeeding through comparable gaps only when it approaches SLOWLY — or
  (B) a SPATIAL perception/gap-selection limit — collisions happen in markedly DENSER local
  obstacle pockets. Per episode at a chosen density it classifies success vs collision from
  closest-approach geometry, then at each episode's closest-approach measures the APPROACH
  forward-command (mean over the last K active steps) and the LOCAL obstacle count within a
  radius, and prints two discriminators: approach-speed gap (collision−success fwd; large +ve
  => lever A) and local-density gap (collision−success obstacle count; large +ve => lever B).
- **Usage:** `python autoresearch_round5b/tools/collision_approach_speed_discriminator.py
  --multi-glob '<.../eval/seed_*/density>' --delta 0.16 --output out.json`
  (or `--eval-dir <one seed density dir>`; knobs `--success-radius 0.6 --collision-thresh 0.65
  --local-radius 1.5 --approach-steps 20`).
- **Applicable when:** a stream's densest-cell failure budget is collision-dominated and you must
  pick the LEVER before a follow-up — RL reward-shaping (braking reward / speed-cap /
  collision-penalty, e.g. d10/d11) vs perception/gap-selection (architecture, e.g. d08). Promoted
  from privileged_rl-B2 (THE round champion) Turn 3: at delta0.16 across 3 seeds (68 coll / 232
  succ) the approach-speed gap was +0.84 (coll fwd median +1.03 vs succ −1.28) with only a +0.52
  local-density gap => DOMINANTLY speed/brake-addressable (already covered by d10/d11) => TERMINAL
  for privileged_rl reward-shaping. Complements `escape_gap_goal_pursuit_bias_probe.py` (that one
  tests steering-under-conflict / corridor geometry; this one tests approach-SPEED vs pocket-density).
  Standard V5 per-`intensity_*` npy schema (commands, trajectories, obstacle_positions, goal_positions).

### `episode_outcome_classifier.py`
- **Description:** Reconstructs PER-EPISODE outcome labels (success / collision / timeout / fall) for a
  V5 six-density eval dir. The evaluator only persists AGGREGATE per-density rates; this recovers WHICH
  episodes are which so you can slice trajectories/commands by outcome. Rule: success = `steps_to_goal
  < 3000` (sentinel); termination step = trajectory freeze point; timeout = froze at ≥ episode_length−10;
  collision = early-term with surface clearance < `contact_thresh` in the last `contact_window` steps;
  else FALL. Self-validates against each density's metrics.json rates (prints a per-density match flag).
- **Usage:** `python autoresearch_round5b/tools/episode_outcome_classifier.py
  --eval-dir <.../eval/seed_X/density> --output labels.json [--contact-thresh 0.05] [--pad-abs 100]`
- **Applicable when:** any mechanism analysis that needs per-episode outcome labels the evaluator did
  not save — e.g. characterising a specific failure mode (isolating fall vs collision episodes),
  command/trajectory conditioning on outcome, or per-episode covariate regressions. **SCHEMA
  DEPENDENCY:** per-`intensity_*` `trajectories/obstacle_positions/steps_to_goal.npy` + `metrics.json`;
  padding sentinel is `|coord| ≥ pad_abs` (V5 pads obstacles at ±1000, so default 100). Validated on
  d06-B2 (17/18 density cells exact vs the evaluator, 1 off-by-one).

### `velocity_clearance_response.py`
- **Description:** Reads out whether a navigation policy BRAKES near obstacles. Reconstructs planar
  speed from consecutive trajectory positions and bins it by ground-truth surface clearance to the
  nearest obstacle (post-termination padding dropped via freeze point). A learned braking/caution
  response = speed decreasing monotonically as clearance → contact; a "fast, no-brake" policy holds
  ~full speed into contact (collides). Reports mean speed per clearance bin + near-contact speed per
  density.
- **Usage:** `python autoresearch_round5b/tools/velocity_clearance_response.py
  --eval-dir <.../eval/seed_X/density> --output vcr.json [--min-density 0.08] [--near-thresh 0.1]`
- **Applicable when:** evaluating ANY braking / caution / clearance-coupled velocity lever — reward-route
  (d06-family) OR potential-based/PBRS (d10/d11 `clearance_braking`). Diagnoses whether the lever
  actually installed a braking BEHAVIOR (and whether it did so consistently across seeds), independent
  of the aggregate success curve. On d06-B2: found a clean monotone braking response in only 1/3 seeds
  (seed_1 speed 0.98→0.43 m/s into contact) while seeds 2&3 held ~1.0-1.3 m/s into contact.
  **SCHEMA DEPENDENCY:** V5 per-`intensity_*` `trajectories/obstacle_positions/steps_to_goal.npy`;
  `--dt` = ctrl_dt (0.02). Complements `density_behavior_clearance_analysis.py` (that reports
  closest-approach clearance + per-density command magnitudes; this reports a speed-VS-clearance response curve).

### `command_channel_clearance_map.py`
- **Description:** Reads out the COMMANDED per-channel velocity map (vx forward / vy
  lateral-strafe / vyaw) of a navigation policy vs density and nearest-obstacle clearance,
  directly from the eval `commands.npy` (NOT reconstructed speed). Per density reports, per
  channel, mean/mean|·|/p95 and engagement fraction (frac |ch|>eps); for the requested cell,
  the channel-vs-clearance table. With ≥2 comma-separated `--eval-dir` arms it pools seeds per
  arm and prints a side-by-side contrast — isolating whether an intervention installed a NEW
  active control channel (a hard-zero channel in a control arm that becomes active + density-
  scaled + proximity-gated in the candidate = the DATA/lever signature).
- **Usage:** `python autoresearch_round5b/tools/command_channel_clearance_map.py
  --eval-dir '<armA_parent_or_seed/density>[,<armB>...]' [--arm-name A,B] --density 0_16
  [--channel-eps 0.05] [--stride 3] --output ccc.json` (each arm root may be a `seed_S/density`
  dir OR a parent containing `seed_*/density`; seeds pooled).
- **Applicable when:** any stream where an intervention adds/reshapes a velocity channel
  (evasive strafe — d07-family; braking; aligned-heading) and you need the COMMANDED-map
  footprint (channel present? density-scaled? proximity-gated?) rather than the
  reconstructed-speed brake readout. Complements `velocity_clearance_response.py` (reconstructed
  SPEED/brake, cannot see commanded vy) and `episode_outcome_classifier.py` (per-episode labels).
  Introduced d07-B3 mechanism-analysis (showed d08-B2 yaw-only vy≡0 at every density vs B3
  evasive vy frac 0.09→0.61 density-scaled, proximity-gated 0.73–0.86 when clr<1m). **SCHEMA
  DEPENDENCY:** V5 per-`intensity_*` `commands/trajectories/obstacle_positions.npy`;
  commands = [vx, vy, vyaw].
