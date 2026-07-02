# Round 5 reusable tools — index

Catalogue of the tools in `autoresearch_round5a/tools/`. The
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
- **Usage:** `python autoresearch_round5a/tools/compute_composite_score.py --eval-dir <density_sweep_dir> --output <out.json> [--weights <json>] [--no-impute]`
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
- **Usage:** `python autoresearch_round5a/tools/two_arm_eval_provenance.py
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
- **Usage:** `python autoresearch_round5a/tools/iql_value_curve_probe.py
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
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5a/tools/jacobian_sensitivity_by_region.py --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output out.json [--num-samples 2000] [--num-lidar 64] [--proximity-bins 5] [--seed 42]`
- **Applicable when:** characterizing what signal a BC/PIL control student actually
  uses (goal vs LIDAR vs action-history), diagnosing obstacle-(in)sensitivity, or any
  covariate-shift / OOD-competence question read off the Jacobian rather than rollout
  success. **Supports `architecture_type=="lidar_attention"` control students** (raises
  a clear error otherwise; extend `build_net` for plain `StudentPolicyNetwork`). CPU-only.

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
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5a/tools/jacobian_penalty_collapse_surrogate.py --checkpoints '<best_a>,<best_b>,...' --labels '0.0,1.5,...' --demo <demos.hdf5> --output collapse.json [--num-samples 2000] [--num-lidar 64]`
- **Applicable when:** explaining WHY a stability/regularizer arm moved (or destroyed)
  a BC policy, or pre-screening whether a proposed Jacobian/sensitivity penalty would
  collapse a policy before paying for the training run. Imports the loader/region
  helpers from `jacobian_sensitivity_by_region.py` (keep both together). CPU-only.

### `velocity_field_decomposition_by_distance.py`
- **Description:** Paradigm-agnostic behavioral diagnostic. For a single density/intensity
  nav eval dir it bins, by REMAINING-DISTANCE-TO-GOAL, the realized goalward velocity,
  realized + commanded planar speed, |commanded vyaw|, realized-heading directional entropy
  (0=coherent, 1=isotropic), and mean-resultant direction. Cleanly separates three failure
  mechanisms that all read as "low success": goal-pursuit CAPTURE-RADIUS / myopia hover
  (cmd_speed collapses + goalward_vel→0 + entropy→1 + mean_resultant→0 beyond some distance),
  CIRCLING at speed (cmd_speed high but heading random), and coherent NON-GOAL drift
  (mean_resultant high, pointing away from goal). Uses realized world-frame velocity for the
  goalward/entropy signals (per-step yaw is usually unlogged); command magnitudes are
  frame-invariant. Optional 3-panel plot.
- **Usage:** `python autoresearch_round5a/tools/velocity_field_decomposition_by_distance.py
  --eval-dir <.../density/intensity_0_01> --output field.json
  [--episodes all|timeout|success] [--episode-length 3000] [--plot field.png]`
- **Applicable when:** explaining WHY a nav policy (ANY paradigm) fails on a density sweep —
  goal-pursuit coherence vs distance, myopia / horizon-truncation, hover-vs-circle, OOD
  behavioral degradation. Reads the standard eval bundle (trajectories/commands/
  goal_positions/steps_to_goal .npy). First used on d11-B1 (discount-shortening myopia).

### `horizon_capture_radius_bound.py`
- **Description:** SWEEP-level design tool (bends `--eval-dir` → `--eval-dirs`). For ≥2 runs
  differing only in PPO discount γ, evaluated in the SAME clean (obstacle-free) density, it
  measures the goal-pursuit capture radius (commanded-speed midpoint crossing — imports the
  binning from `velocity_field_decomposition_by_distance.py`), fits capture-radius vs
  effective horizon H_eff=1/(1-γ), and emits the bound `γ ≥ 1 − (K·v_step)/R_max` — the
  minimum γ that keeps goal-pursuit coherent out to a goal-distribution radius R_max. Converts
  a discount-shortening NEGATIVE into a positive guardrail. On d11-B1: γ=0.985→radius 9.2m vs
  γ=0.9951→31m (no hover in the 30×30 arena); fit R≈0.138·H_eff; the anchor γ=0.9951 sits at
  the minimum safe horizon for the arena (R_max≈28m → γ≥0.9951).
- **Usage:** `python autoresearch_round5a/tools/horizon_capture_radius_bound.py
  --eval-dirs '<dir_g1>,<dir_g2>' --gammas '0.985,0.9951' --output bound.json
  [--arena-radii '20,25,28,30'] [--hover-floor 0.16] [--max-speed 1.4] [--plot bound.png]`
- **Applicable when:** any future privileged_rl / pure_rl discount-or-horizon tuning stream
  wants to know how short a horizon is still safe for the arena's goal-distance distribution.
  Run from `tools/` (or add it to PYTHONPATH) so the `velocity_field_decomposition_by_distance`
  import resolves.

## Data preparation

### `slice_obs_to_v3.py`
- **Description:** Slices V5 75D demos → V3 66D (drops the 9D action-history tail;
  `obs[:, :66]`). All non-`observations` keys copied verbatim.
- **Usage:** `python autoresearch_round5a/tools/slice_obs_to_v3.py` — input→output
  pairs are the hardcoded `PAIRS` list in the file; edit it for other bundles.
- **Applicable when:** producing 66D (no action-history) demos for a V3-arm /
  action-history-ablation training run.

### `slice_obs_to_hist1.py`
- **Description:** Slices V5 75D demos → 69D "previous-action-only"
  (`action_history_len=1`). NON-contiguous slice (the 9D block is oldest-first;
  keeps only `a_{t-1}`). Middle column of the {0,1,3} history sweep.
- **Usage:** `python autoresearch_round5a/tools/slice_obs_to_hist1.py` — `PAIRS`
  hardcoded; edit for other bundles. Eval the resulting 69D students with env
  `action_history_len=1`.
- **Applicable when:** producing 69D (k=1) demos for an action-history ablation.

## Ops

### `upload_v5_demos_to_hf.py`
- **Description:** Publishes the V5 demo bundle (`v5_clean.hdf5`,
  `v5_clean_trajectory.hdf5`, scenarios + sidecars) to a Hugging Face dataset
  repo, auto-generating a README with provenance (git SHA, params).
- **Usage:** `python autoresearch_round5a/tools/upload_v5_demos_to_hf.py --repo-id <user>/playground-test-v5-demos [--private] [--revision <branch>]` (needs `hf auth login`).
- **Applicable when:** republishing a refreshed demo bundle after re-collection
  (see CLAUDE.md "Data download").

### `reactive_response_surface_density_invariance.py`
- **Description:** Tests whether a velocity-command navigation policy's REACTIVE map
  is a density-invariant function of local obstacle geometry, and whether a
  cross-density generalization gain is genuine competence vs a state-visitation
  artifact. Over reactive-band steps it bins by (signed surface clearance to
  nearest obstacle, |bearing-to-nearest| vs travel direction) and records commanded
  vx and |vyaw|; compares two densities cell-by-cell over cells populated at BOTH
  (occupancy-weighted |Δ| and signed Δ of vx and |vyaw|); and reports the
  per-density visited-clearance distribution (incl. near-contact fraction).
- **Usage:** `python autoresearch_round5a/tools/reactive_response_surface_density_invariance.py --eval-dir <arm density-sweep dir> --densities 0.04,0.16 --output out.json [--plot vx.png] [--band 4.0] [--robot-radius 0.3] [--obstacle-radius 0.3]`
- **Applicable when:** explaining WHY a density-sweep generalization result moved, or
  whether a policy is reactively density-invariant. The yaw-channel occ-weighted |Δ|
  is the steering/angular-fidelity discriminator (small=stable steering map); the
  visited-clearance distribution is the honest falsifier (similar near-contact
  fraction across density => the policy ENTERS the hard states and a success gain
  there is competence, not visitation avoidance). Expects per-density
  trajectories/obstacle_positions/steps_to_goal/commands.npy (V5 evaluator layout;
  padding default −1000). Promoted from d07-B1 (reanalysis_turn_3.py).

### `collision_geolocation_paired_contrast.py`
- **Description:** Confound-closer for any two-arm density-sweep A/B with eval
  scenarios SHARED by episode index (fixed-seed V5 eval). Two generic primitives:
  (1) geometric collision reclassification robust to NON-terminal-collision envs
  (a collided episode runs to the full horizon with steps_to_goal==episode_length,
  so an early-termination classifier finds zero collisions); a non-success episode
  is a collision if the robot centre reaches within --contact-dist of an obstacle,
  impact=first contact step. (2) Paired identical-scenario contrast: for every
  scenario where arm-B collides, report arm-A's outcome on the byte-identical
  field/start/goal, plus the hit obstacle's nearest-rank in arm-B's approach
  ("did it have the obstacle it hit").
- **Usage:** `python autoresearch_round5a/tools/collision_geolocation_paired_contrast.py --arm-a-eval <dir> --arm-b-eval <dir> --arm-a-name A --arm-b-name B --densities 0.12,0.16 --output out.json [--contact-dist 0.65] [--goal-radius 0.5]`
- **Applicable when:** an A/B's failure is collision-dominated and you need to
  separate "the geometry is harder" from "this arm's representation/recipe is worse"
  — if arm-A succeeds on many scenarios arm-B crashes (identical field), geometry is
  not the cause. The geometric-collision reclassification is reusable on its own for
  any non-terminal-collision V5 eval. NOTE: the KNN rank-swap machinery from the
  d07-B1 source script was deliberately NOT promoted (representation-specific).
  Promoted from d07-B1 (reanalysis_turn_2.py).

### `collision_reaction_geometry_by_density.py`
- **Description:** Density-agnostic diagnostic of HOW a nav policy collides, from a
  standard V5 evaluator density-sweep bundle. Two reusable primitives: (1) geometric
  outcome reclassification robust to non-terminal-collision envs (collision = trajectory
  FREEZES with terminal clearance < --contact-dist; success = steps_to_goal < episode_length;
  else timeout); (2) per-density pre-impact heading-commitment + collision geometry — mean
  |vyaw| & vyaw-std in the --window steps before impact, mean vx into impact (slowdown?),
  reaction window (steps the HIT obstacle stayed within --react-radius before impact),
  clearance-dropoff rate, and "straight-in" fraction (vyaw-std<0.10 = no evasive turn).
  Separates an oscillation/decision-jitter (memoryless) failure (high vyaw activity) from a
  committed-heading reactivity failure (straight-in, full speed, LONG reaction window).
- **Usage:** `python autoresearch_round5a/tools/collision_reaction_geometry_by_density.py
  --eval-dir <density-sweep dir> --output out.json [--densities 0.12,0.16] [--window 30]
  [--react-radius 1.5] [--contact-dist 0.65] [--episode-length 3000]`
- **Applicable when:** any collision-dominated nav density sweep (ANY paradigm) where you
  need to know the FAILURE TYPE — is the policy jittering (memory/oscillation deficit) or
  driving committed/full-speed into obstacles it had time to avoid (reactivity deficit)? A
  long reaction window + high straight-in fraction refutes detection-latency and oscillation.
  Promoted from pil_trajectory-B1 (reanalysis_turn_1.py).

### `premature_avoidance_release_fingerprint.py`
- **Description:** Mechanistic discriminator that separates PREMATURE AVOIDANCE RELEASE /
  goal-pull from "failure to avoid" and from a memory/oscillation deficit. Per episode, in the
  close-range window (clearance in [--win-lo,--win-hi] m to the RELEVANT obstacle — the hit
  obstacle for collisions, the global-min-clearance obstacle for successes), it computes the
  fingerprint `premature_release := (d|heading-goal_bearing|/dstep < 0) AND (d clr/dstep < 0)`
  — heading rotating BACK toward goal while the obstacle is still closing (can't be faked by a
  peripheral near-miss). Contrasts COLLISION vs SUCCESS: release-conjunction fraction, mean
  close-range deflection-derivative and clearance-derivative (the discriminator: collisions are
  still closing while heading returns to goal; successes' obstacle is already RECEDING), and a
  committed-episode retention ratio (mean|defl|<1m / peak, only on episodes with peak >
  --commit-peak). Executed-path deflection (heading = motion direction; valid for unicycle /
  pure-pursuit vy===0 and tracks travel direction for holonomic).
- **Usage:** `python autoresearch_round5a/tools/premature_avoidance_release_fingerprint.py
  --eval-dir <density-sweep dir> --output out.json [--densities 0.12,0.16] [--win-lo 0.7]
  [--win-hi 1.5] [--commit-peak 0.40] [--contact-dist 0.65]`
- **Applicable when:** explaining WHY a collision-dominated nav arm fails at high density —
  specifically to test goal-pursuit-bias-overriding-avoidance at short range (a SPATIAL
  plan-horizon / closed-loop-reactivity deficit) vs absence of avoidance vs temporal-memory.
  The release-conjunction is the load-bearing cut (retention is a noisy secondary). On
  pil_trajectory-B1 it showed the dense-tier failure is close-range release, explaining why
  action-history k=1 (temporal context) could not lift the dense tiers. Promoted from
  pil_trajectory-B1 (reanalysis_turn_3.py).

### `jacobian_sensitivity_ood_states.py`
- **Description:** OOD-state sibling of `jacobian_sensitivity_by_region.py`. Re-probes the
  input-Jacobian region-sensitivity (goal / LIDAR / prev-action shares + total ||J||) at the
  policy's OWN eval-visited states at ANY (incl. out-of-distribution) density, conditioned on
  near-collision states. Faithfully RECONSTRUCTS the exact 75D env observation at sampled
  visited states from the saved rollout arrays (trajectories/obstacle_positions/goal_positions/
  commands) using the env's own `simulate_lidar_2d_with_obstacles` (circles r=0.3), finite-diff
  heading, and recorded action history. Cross-validate by reconstructing an in-dist density and
  comparing to the demo-based tool (on d09-B1 the reconstructed OFF goal-share 92.6% matched the
  demo 94.9%). CPU-only; lidar_attention control students.
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5a/tools/jacobian_sensitivity_ood_states.py --checkpoint <.../checkpoints/best> --eval-dir <.../eval/<arm>/seed_N/density/intensity_0_12> --output out.json [--num-samples 300] [--k-hist 3] [--near-thresh 0.15]`
- **Applicable when:** any OOD-competence / covariate-shift question where the in-distribution
  Jacobian must be checked against the regime where failures actually happen (high density,
  near-collision). Adjudicates "is the policy blind, or sensitive-but-low-gain?" at the states
  that matter. Promoted from d09-B1 (reanalysis_turn_1.py); extends the demo-only sibling.

### `command_responsiveness_probe.py`
- **Description:** Cheap, no-retrain, no-network closed-loop falsifier (pure numpy on saved
  rollouts). For two arms A/B per density, computes the per-step command-change ||Δcommand||
  as a function of distance-to-nearest-obstacle: the HEADLINE slope d||Δcmd||/d(-d) for d<2.5m
  plus a binned ||Δcmd||-vs-distance table, alongside command magnitude and lag-1 autocorrelation
  (vx, vyaw) controls. A responsive avoider's command-change RISES sharply as an obstacle nears;
  a frozen / gain-collapsed policy stays FLAT. Reads `commands.npy` / `trajectories.npy` /
  `obstacle_positions.npy` from `main.py evaluate`; ignores sentinel-padded obstacles and
  truncates the frozen post-termination tail.
- **Usage:** `python autoresearch_round5a/tools/command_responsiveness_probe.py --on-base <eval/on/seed_1/density> --off-base <eval/off/seed_1/density> --densities 0_04 0_12 0_16 --output out.json` (single-arm: pass the same dir to both, or read one arm's block)
- **Applicable when:** explaining a collision-dominated nav arm by asking "does the policy actually
  MODULATE its action as an obstacle approaches, or freeze?" — a behavioral confirmation of an
  open-loop gain/Jacobian finding, or a standalone cheap probe that separates real signal from
  run-to-run luck on ANY paradigm's saved rollouts. Promoted from d09-B1 (reanalysis_turn_2.py).

### `multiseed_composite_aggregator.py`
- **Description:** Universal multi-seed aggregation for a V5 density-sweep experiment.
  From an eval bundle laid out as `<eval-dir>/seed_<S>/density/intensity_<DEN>/metrics.json`,
  computes per-seed composite scores (density-weighted success, canonical weights/denom), the
  N-seed mean + stratified percentile-bootstrap 95% CI on the composite, per-density mean +
  bootstrap CI + std, Δ of the composite vs a paradigm-anchor bar AND a tuned bar (with
  CI-separation flags), and an optional falsification-clause check ("do the named bands each
  rise ≥ THRESH over their per-band anchor?"). Paradigm-agnostic; all paths/anchors are CLI args.
- **Usage:** `python autoresearch_round5a/tools/multiseed_composite_aggregator.py --eval-dir <.../eval> --seeds 1,2,3 --anchor-bar 83.0 --tuned-bar 87.5 --anchor-bands 100,100,96,87,69,73 --falsify-bands 0_12,0_16 --falsify-thresh 4.0 --output out.json` (weights default 1,1,1,1.5,2,2.5; denom defaults to sum(weights))
- **Applicable when:** ANY multi-seed terminal aggregation — the workhorse that turns N seeds'
  per-density metrics.json into the reportable composite±CI, per-band Δ vs both bars, and the
  falsification verdict. Replaces per-stream ad-hoc agg_Nseed.py copies. Promoted from d10-B1
  (scratchpad/agg_3seed.py, kkanbu-directed register turn).

### `competence_edge_locator.py`
- **Description:** Locates a policy's "upper competence edge" on a density sweep — the density
  TRANSITION with the steepest success drop (the cliff) — and compares a baseline success-band
  vector to a tuned one to test whether a tuning knob RELOCATED that edge up/down a density step.
  An edge that slides up one step (cliff flattens, new steepest drop appears one density higher)
  is the coverage-window-SHIFT signature; an unchanged edge transition argues against a window
  shift at the cliff level. Tuned bands come from `--tuned-bands` or are read as the N-seed mean
  success_rate from an `--eval-dir`. (Deliberately ships ONLY the cliff-relocation logic; the
  close-range modulation index from the source script was confounded by obstacle occupancy and
  is excluded.)
- **Usage:** `python autoresearch_round5a/tools/competence_edge_locator.py --densities 0.01,0.02,0.04,0.08,0.12,0.16 --baseline-bands 100,100,96,87,69,73 --eval-dir <.../eval> --output out.json` (or `--tuned-bands 100,98.3,97.3,88.3,80,70` instead of `--eval-dir`)
- **Applicable when:** any tuning-lever A/B (entropy, LR, clip, core-MLP, aux loss, …) where you
  must distinguish "knob slid the competence window up/down a density step (coverage-window-shift)"
  from "knob produced a genuinely flatter/density-invariant curve." The discriminator that
  delivered the d10-B1 verdict. Promoted from d10-B1 (scratchpad/reanalysis_turn_3.py, cliff half).

> Held in scratchpad (NOT promoted, per kkanbu — needs to earn generality on a second collision
> sweep first): d10-B1 `scratchpad/reanalysis_turn_2.py` — collision closing-speed-at-contact
> CONDITIONED on local boxed-in obstacle count (1-2 "should-have-handled" vs 3+ "enclosed"), the
> clean "charged-through vs physically-cornered" discriminator. Future name if it recurs:
> `closing_speed_by_local_enclosure.py`.

> **Note (2026-06-28, privileged_rl-B1 initial-analyzer):** `collision_reaction_geometry_by_density.py`
> works on current R5a evaluator bundles, but **crashes on the old batch-0 anchor-source bundles**
> (e.g. <user> `.../round5-V5-env/generalizability/privileged_rl_20260409_164235/density`): their
> `trajectories.npy` is saved as pickled object arrays, so `np.load(...)` raises
> `ValueError: This file contains pickled (object) data`. For a B1-vs-B0 paired collision-geometry
> contrast, copy the tool to `scratchpad/` and add `allow_pickle=True` to the `np.load` calls.

### `failure_closest_approach_by_outcome.py`
- **Description:** For one density's saved eval rollouts, computes each episode's CLOSEST
  APPROACH to the goal (min distance-to-goal over the trajectory) and splits episodes into
  success / collision / timeout, then summarizes the closest-approach distribution per outcome.
  With `--capture-radius R`, reports the fraction of collision episodes that got INSIDE R before
  dying (and a `verdict_hint`). This resolves the mechanism fork that recurs whenever a
  high-density (δ=0.16) cliff must be attributed: failures crash NEAR the goal (closest approach
  small, mostly inside R) => CLUTTER/COMMITMENT failure; failures stall/crash FAR out (large,
  outside R) => MYOPIA/value-reach failure. Collision/timeout split is an early-trajectory-freeze
  heuristic — validate it against the eval `metrics.json` collision_rate/timeout_rate (it
  over-counts collisions for slow-hover *degraded* policies), but the closest-approach geometry
  it reports is LABEL-INDEPENDENT and is the load-bearing signal.
- **Usage:** `python autoresearch_round5a/tools/failure_closest_approach_by_outcome.py --eval-dir <.../eval/seed_2/density/intensity_0_16> --output out.json [--capture-radius 15.9] [--move-eps 1e-3] [--ep-len 3000]`
- **Applicable when:** attributing a density-cliff to a mechanism for any privileged_rl/offline_rl
  restore-tuning A/B — deciding "fails near the goal (clutter/commitment, lever = reactive
  braking)" vs "fails far out (myopia/value-reach, lever = discount/horizon)". Pair the
  `--capture-radius` with the empty-board (δ=0.01) capture radius from
  `horizon_capture_radius_bound.py` for a principled, non-arbitrary inside/outside threshold.
  Promoted from d11-B1 3-seed re-examination (`scratchpad/reanalysis_3seed_turn_2.py`); it is what
  separated the honest clutter/commitment δ=0.16 failure from the confounded single-seed myopia
  story.

> Held in scratchpad (NOT promoted, per kkanbu — earns its own slot only if the checkpoint-quality
> confound bites a second time): d11-B1 `scratchpad/reanalysis_3seed_turn_1.py` — the MULTI-SEED
> capture-radius-by-checkpoint-QUALITY probe (runs `horizon_capture_radius_bound.py`'s measurement
> across seeds with eval-reward as a controlled axis, to separate a recipe property from a
> degraded-checkpoint artifact). The cleaner generalization is to fold the quality-controlled axis
> into `horizon_capture_radius_bound.py` itself, or route provenance through
> `two_arm_eval_provenance.py`. Future name if it recurs: `capture_radius_by_checkpoint_quality.py`.

### `braking_curve_and_speed_floor_probe.py`
- **Description:** For a velocity-command nav policy's saved eval rollouts (ANY paradigm), bins mean
  commanded vx by SURFACE clearance to the nearest obstacle (the braking law — does it slow as obstacles
  near?) AND reports the vx distribution floor / low-speed-mass fraction / open-space-vs-near-contact
  means. The speed-floor stats are the discriminator that separates a LEARNED fast-forward operating
  point (vx range reaches low but is rarely used) from an output-range / action-scaling CLAMP (low vx
  physically unreachable). Complements `velocity_field_decomposition_by_distance.py` (bins by
  distance-to-GOAL) and `command_responsiveness_probe.py` (||Δcmd|| slope, not vx-magnitude floor).
- **Usage:** `python autoresearch_round5a/tools/braking_curve_and_speed_floor_probe.py
  --eval-dir <.../arm/seed_N/density> --densities 0_04,0_08,0_12,0_16 --output braking.json
  [--plot braking.png] [--robot-radius 0.3] [--obstacle-radius 0.3] [--slow-thresh 0.7]`
- **Applicable when:** explaining a collision-dominated / low-success velocity nav arm, or any density
  sweep where you must know whether the policy modulates forward speed for obstacles and whether its
  speed distribution is a learned choice vs a clamp. Pair the floor read with
  `open_loop_vs_eval_emitted_divergence.py` to decide which. Reads the standard V5 main.py-evaluate
  bundle (commands/trajectories/obstacle_positions .npy). Promoted from d06-B1 (reanalysis_turn_2.py).

### `open_loop_vs_eval_emitted_divergence.py`
- **Description:** Evaluator action-transform VALIDITY CHECK — does the evaluator's action transform
  distort what a BC/PIL velocity head actually learned? CPU partial-restores the head (SingleDeviceSharding,
  GPU-saved Orbax), predicts raw `apply()` on demo states (the BC-minimized quantity, should track the
  expert target incl. braking), then applies the documented evaluator transform and reports the
  divergence: vx floor, braking-step fraction before vs after, and per-frame inflation on expert-braking
  rows, with a `braking_eliminated` flag. Catches the d06-B1 failure mode where a head that applies tanh
  internally + is BC-trained to target-matched values gets routed through the raw-logit MLP eval path
  (re-tanh + affine scaling with a +0.75 vx OFFSET), making braking (vx→0) structurally unreachable and
  masquerading as a learned "fast-forward" architecture property. Compares raw-vs-emitted (NOT a rollout),
  so it isolates the integration layer from covariate shift — cheap.
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5a/tools/open_loop_vs_eval_emitted_divergence.py
  --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output div.json --arch pointnet
  --eval-mode tanh_scale --internal-tanh [--num-samples 60000] [--brake-thresh 0.3]` (eval-mode
  `passthrough` for internally-scaled heads e.g. lidar_attention; `--scales/--offsets` default to the
  codebase velocity values [0.75,0.6,1.2]/[0.75,0,0]). `--arch` ∈ {pointnet, mlp, lidar_attention}.
- **Applicable when:** BEFORE attributing any closed-loop deficit to a mechanism — run it on every
  paradigm/architecture to confirm the result reflects the policy, not an eval-path action transform.
  This is the guard that turned the d06-B1 "permutation-invariance fails" story into "evaluator scaling
  bug floored out the set head's learned braking." Promoted from d06-B1 (reanalysis_turn_3b_evalscale.py).

### `ood_tail_failure_modes.py`
- **Description:** Paradigm-agnostic OOD-tail failure-mode decomposition for a density
  sweep. Splits each density's episodes into success / timeout / collision-or-fall (via
  `steps_to_goal` + last-moving-step) and, on the TIMEOUT subset, computes path-stretch
  (path length / straight-line goal distance — separates LOCAL TRAPPING `<1` from a
  globally circuitous detour `>>1`), heading-vs-bearing residual (steady MIS-HEADING),
  and heading-jitter (OSCILLATION / indecision). Pulls aggregate `path_efficiency` /
  `command_smoothness` from metrics.json. Auto-detects the `intensity_*` / `density_*` /
  `d_*` layouts and the `density/` nesting.
- **Usage:** `python autoresearch_round5a/tools/ood_tail_failure_modes.py --eval-dir <eval_dir> --output <out.json> [--densities 0.12 0.16] [--moving-eps 1e-4] [--timeout-frac 0.9]`
- **Applicable when:** explaining WHY a high-density / OOD tail collapses (the failure
  MIX behind a success rate), for ANY paradigm (RL/IQL/PIL). Distinguishes "goes passive"
  vs "locally trapped" vs "steadily mis-headed" vs "dithers". Complements
  `compute_composite_score.py` (the scalar) and `two_arm_eval_provenance.py` (checkpoint
  provenance). Promoted from offline_rl-B1 mechanism analysis (kkanbu-directed): there the
  IQL δ=0.16 tail was local-trapping (stretch 0.59) + persistent ~86° mis-heading, shared
  across checkpoints — the signature that the wider actor core left untouched.

### `knife_edge_margin_flip_contrast.py`
- **Description:** Seed-variance-vs-mechanism DENOISER for a two-arm density-sweep A/B whose
  eval scenarios are BYTE-IDENTICAL across seeds AND arms (fixed eval scenario seed; standard
  V5 main.py-evaluate). Per shared episode (paired by index) it computes the tightest
  SUCCESSFUL-thread clearance (min surface-surface distance to an obstacle over the seeds where
  the episode succeeded — a NON-circular scenario-tightness measure), classifies episodes as
  always-success / outcome-FLIP / never-success across seeds, then reports the two cuts that
  separate luck from mechanism: (1) MEAN-SHIFT / knife-edge-mass check (do both arms have the
  same margin distribution + flip count? same ⇒ any per-seed variance asymmetry is sampling
  noise over a shared knife-edge set, NOT a mechanism; a shifted mean ⇒ a real behavior change);
  (2) FLIP-vs-margin + shared-set check (are the flips the LOW-margin episodes, and is the flip
  set shared across arms by Jaccard?). Verifies scenario identity across seeds/arms and warns on
  violation.
- **Usage:** `python autoresearch_round5a/tools/knife_edge_margin_flip_contrast.py
  --arm-a-eval <arm-A root with seed_<S>/density/...> --arm-b-eval <arm-B root>
  --arm-a-name in_family --arm-b-name holdout --seeds 1,2,3 --density 0_16 --output knife.json
  [--knife 0.30] [--robot-radius 0.3] [--obstacle-radius 0.3]` (if the layout is
  `eval/seed_<S>/<arm>/...`, symlink per-arm roots `armroot_<arm>/seed_<S> -> eval/seed_<S>/<arm>`).
- **Applicable when:** ANY multi-seed two-arm A/B where one arm shows a larger per-seed success
  variance and you must decide "real arm-induced mechanism difference vs 3-seed sampling noise
  over a shared knife-edge regime of marginal near-collision episodes." Orthogonal to
  `two_arm_eval_provenance.py` (checkpoint provenance) and `failure_closest_approach_by_outcome.py`
  (single-arm outcome geometry). Promoted from d07-B2 (reanalysis_turn_3.py, kkanbu-directed
  register turn): there it showed both arms have an identical δ0.16 margin distribution (mean
  0.208 vs 0.209, ~76% knife-edge mass, ~32 flip episodes each, flips at ~1/3 the stable margin) —
  reframing the headline "holdout adds tail variance" as seed noise over a shared knife-edge board,
  not a holdout-induced mechanism.

### `egocentric_bearing_sector_labeler.py`
- **Description:** Stripped, taxonomy-FREE geometric primitive: for each eval episode's START
  pose, computes which egocentric bearing SECTORS (front/left/right by default, or a caller-supplied
  `name:center_deg` set; beam0=fwd, +CCW) contain a NEAR obstacle, directly from saved
  trajectories + obstacle_positions — NO env LIDAR sim, NO checkpoint. Returns per-episode sector
  near-occupancy (obstacle angular extent overlaps the sector fan AND surface within
  `--reactive-radius`) + per-sector min clearance + aggregate occupancy fractions. Deliberately
  ships ONLY the bearing-occupancy core; it imposes NO motif taxonomy and NO metric split — the
  CALLER combines sectors into labels (e.g. a GATE conjunction left&right&!front) and decides what
  to split. (The experiment-specific motif logic was intentionally NOT promoted, per kkanbu.)
- **Usage:** `python autoresearch_round5a/tools/egocentric_bearing_sector_labeler.py
  --eval-dir <.../density/intensity_<DEN>> --output sectors.json [--reactive-radius 3.5]
  [--sector-half-deg 28.125] [--sectors front:0,left:90,right:270] [--obstacle-radius 0.3]`
- **Applicable when:** any analysis that needs to split an eval metric by LOCAL obstacle-bearing
  geometry at decision time (motif/sector membership, directional-clutter conditioning) without a
  network or env LIDAR sim. Provide the geometric occupancy; build your own taxonomy on top.
  Promoted (stripped to the geometric core) from d07-B2 reanalysis_turn_1.py.

### `command_variance_vs_mean_discriminator.py`
- **Description:** Is a short-range command anomaly in the VARIANCE or the MEAN? For a
  velocity-command nav policy's saved rollouts, bins per-step commanded-vx MEAN, STD, forward
  fraction, and lag-1 autocorrelation (within-episode, same-bin pairs = jitter measure) by
  surface clearance to nearest obstacle, contrasting a high-density (OOD) band against an
  in-distribution band. Discriminator: NOISE-LEAK ⇒ vx-STD spikes + lag-1 autocorr drops near
  contact (relative to mid-range AND in-distribution) → exploration noise surviving the
  deterministic-eval rollout, lever = sampling temperature; DETERMINISTIC-MEAN ⇒ STD flat but
  MEAN vx moves → the trained mean shifted, lever must target the mean. On pure_rl-B1 it cleanly
  REFUTED the noise-leak reading (std flat ~1.35–1.46, AC≈0.999 everywhere) → the entropy bump's
  late-release brake is a deterministic-mean property.
- **Usage:** `python autoresearch_round5a/tools/command_variance_vs_mean_discriminator.py --eval-dir <.../eval> --seeds 1,2,3 --densities 0.04,0.12,0.16 --output varmean.json [--plot varmean.png] [--robot-radius 0.3] [--obstacle-radius 0.3]` (single-arm: point `--eval-dir` at one `.../seed_N/density` and omit `--seeds`)
- **Applicable when:** BEFORE committing to a mechanism for any velocity-policy tuning A/B
  (entropy, LR, clip, reward weight, core-MLP, …) — decide whether a short-range anomaly is a
  sampling-noise leak or a deterministic-mean shift. Not redundant with
  `command_responsiveness_probe.py` (||Δcmd|| slope vs distance — a different question). Promoted
  from pure_rl-B1 (reanalysis_turn_2.py, kkanbu-directed).

### `closing_speed_vs_gap_pareto_by_outcome.py`
- **Description:** Event-level Pareto of carried CLOSING SPEED vs the GAP a nav policy actually
  reaches, split by outcome — the instrument for "is a single short-range speed/commitment knob
  trading success ACROSS densities?" Per episode: `carried_vx` = mean commanded vx over the
  approach window (clearance < `--band`, up to the tightest-clearance step); `min_clr` = clearance
  reached; outcome = success (reached goal) / collision (froze + terminal clearance < `--contact`)
  / timeout. Reports per-density per-outcome carried_vx/min_clr and the load-bearing Pareto
  contrast (extreme-density collisions vs each density's tight-gap successes). Discriminator: if
  collisions are the UNDER-BRAKED tail (carried_vx least-negative/forward) and the same
  carried-speed regime threads moderate-density wider gaps to success but charges through
  extreme-density tighter gaps, the cross-density TRADE is event-forced; if collisions sit at the
  braking FLOOR, the failure is physical enclosure, not a speed lever. On pure_rl-B1: δ0.16
  collisions carried +0.094 (forward into contact) vs δ0.16 successes −0.302 → late-release brake.
- **Usage:** `python autoresearch_round5a/tools/closing_speed_vs_gap_pareto_by_outcome.py --eval-dir <.../eval> --seeds 1,2,3 --densities 0.12,0.16 --output pareto.json [--plot pareto.png] [--band 1.0] [--contact 0.10] [--tight 0.6] [--robot-radius 0.3] [--obstacle-radius 0.3]`
- **Applicable when:** any collision-dominated nav density sweep (ANY paradigm) where you suspect a
  single speed/commitment knob (entropy, reward weight, discount, clip, …) lifts moderate densities
  while crashing extreme ones. Distinct from `failure_closest_approach_by_outcome.py`
  (closest-approach endpoint by outcome) — this is the carried-speed-vs-gap lever-tradeoff scatter.
  Promoted from pure_rl-B1 (reanalysis_turn_3.py, kkanbu-directed register turn).

### `command_filter_smoother_vs_commitment_probe.py`
- **Description:** Mechanism discriminator for a TEST-TIME, command-side POST-FILTER A/B on a
  frozen nav policy (HyRL-style hysteresis deadband / low-pass smoother / any downstream rule
  that suppresses sub-threshold sign reversals on one command channel). Separates "LOW-PASS
  SMOOTHER" from "TOPOLOGICAL COMMITMENT" by replaying the committed-side state machine (matches
  `src/navigation/control/hysteresis.py`) over the CONTROL arm's raw command stream (the
  deadband=0 bit-pass-through = the frozen policy's raw output) and reporting: (a) fire-event
  |command| magnitude histogram on the acted-on channel (all-small => smoother; a population
  above the deadband => a real decisive-reversal event class — `n_fire_above_deadband`);
  (b) suppressed-segment DURATION histogram (1-step jitter vs long-lock tail); (c) the
  deadband→fire-count TRANSFER curve (explains a composite plateau — fires grow while the metric
  saturates ⇒ extra suppression is off the causal path); (d) realized closed-loop sign-flip
  reduction per density CONTROL-vs-FILTER (an INVERTED gradient — largest reduction in-distribution,
  ~0 at the OOD tail — is the smoother fingerprint). Emits a `verdict_hint`. Pure numpy on saved
  rollouts, no network/retrain, cheap.
- **Usage:** `python autoresearch_round5a/tools/command_filter_smoother_vs_commitment_probe.py
  --eval-dir <.../eval/seed_1/db_0p0> --filter-dir <.../eval/seed_1/db_0p8> --channel 2
  --deadbands 0.2,0.4,0.6,0.8 --output smoother_vs_commit.json [--characterize-deadband 0.8]
  [--commit-deadzone 0.05] [--densities 0_04,0_16]` (`--filter-dir` optional, enables (d);
  `--channel` 0=vx/1=vy/2=vyaw).
- **Applicable when:** any downstream command-side post-filter slot (deadband / hysteresis /
  low-pass / sign-commitment module layered on a frozen policy) where you must decide whether the
  filter is a smoother or a genuine topological-commitment mechanism, and explain a composite
  plateau. Reads the standard V5 `main.py evaluate` bundle
  (`density/intensity_<DEN>/{commands.npy,steps_to_goal.npy}`). Promoted from d09-B2
  (reanalysis_turn_1.py, kkanbu-directed register turn — verdict: the vyaw deadband was a low-pass
  smoother, not L/R commitment; zero |vyaw|>0.8 reversals + density-inverted flip reduction).

### `braking_channel_jacobian_paired_by_proximity.py`
- **Description:** Paired input-Jacobian contrast of ONE action channel vs the LIDAR
  block, sliced by nearest-obstacle proximity, for plain-MLP `StudentPolicyNetwork`
  control students. Samples the SAME demo states for a baseline + one-or-more candidate
  checkpoints (paired-on-shared-states), computes d(action_c)/d(LIDAR) via jacrev, and
  reports per-proximity-bin braking sensitivity ||d(action_c)/d(LIDAR)|| + signed slope
  d(action_c)/d(nearest-beam) (bin0 = obstacle closest = contact regime). Promoted from
  pil_control-B1 turn-1 mechanism analysis.
- **Usage:** `PYTHONPATH=<repo>/src python autoresearch_round5a/tools/braking_channel_jacobian_paired_by_proximity.py --baseline <B0/checkpoints/best> --candidate <cand/checkpoints/best> [--candidate ...] --demo <demos.hdf5> --output out.json [--action-channel 0] [--proximity-bins 5] [--num-samples 1500]`
- **Applicable when:** a single-axis A/B (e.g. a training-time regularizer / aug / arch
  tweak) and you need to know whether it actually changed the reactive LIDAR->action map
  and WHERE on the obstacle-proximity range the change lives (mid-range vs short-range
  contact regime) — discriminates "changed reactivity" from "only shuffled
  state-visitation". Complements `jacobian_sensitivity_by_region.py` (which is
  lidar_attention-only and reports whole-region shares, not a paired single-channel
  proximity slice). Plain-MLP arch only; obs layout [goal | LIDAR | act-hist].

### `avoidance_alignment_probe.py`
- **Description:** Turn-rate-vs-nearest-obstacle-anti-bearing avoidance alignment, binned by the count
  of competing near-ahead obstacles (clutter). Reconstructs heading from trajectory motion (valid when
  the strafe channel ~0) and nearest-obstacle bearing from obstacle world positions; alignment =
  -sign(beta)*sign(cmd[channel]) (+1 turns away, -1 toward). A clutter-conditioned alignment collapse
  is the behavioral fingerprint of a permutation/cardinality-invariant pooling head (keeps min-range
  VALUE, discards the bearing). Pure numpy on saved rollouts; the DIRECTIONAL/steering complement to
  the speed-floor and ||Δcmd||-slope probes.
- **Usage:** `python autoresearch_round5a/tools/avoidance_alignment_probe.py --eval-dir <.../arm/seed_N/density> --densities 0_04,0_16 --action-channel 2 --output align.json [--near-m 1.0] [--cone-deg 60] [--clutter-m 1.5]`
- **Applicable when:** a collision-dominated / OOD-tail-localized success deficit in a velocity nav arm
  where you suspect AVOIDANCE STEERING (not speed) degrades under obstacle clutter (set/PointNet pooling
  heads vs fixed-order encoders). NOTE: free-running-rollout probe -> a cross-arm gap is SELECTION-
  confoundable; follow up with `matched_state_counterfactual.py` to convert it to a control verdict.
  Promoted from d06-B1 (corrected_turn1_steering.py).

### `matched_state_counterfactual.py`
- **Description:** Separates SELECTION from CONTROL by running TWO restored heads on a COMMON, identical
  logged state set. Reconstructs the V5 obs (base 2D + 64-beam LIDAR re-raycast) at one arm's logged
  states, runs both heads on the same inputs, and compares a per-step behavioral metric (avoidance
  alignment). Gap survives matched states => control deficit; collapses => selection. Has a REQUIRED
  VALIDATION GATE: the generating head's predicted action on reconstructed obs must agree with its
  actually-emitted action (commands.npy) — without it the reconstruction can silently lie (the residual
  is symmetric across heads, so the relative comparison stays fair).
- **Usage:** `PYTHONPATH=<worktree>/src python autoresearch_round5a/tools/matched_state_counterfactual.py --eval-root <.../eval> --train-root <.../training> --src-path <worktree>/src --seed 1 --den 0_16 --arch-a pointnet --arm-a set_invariant --arch-b mlp --arm-b fixed_vector --n-max 3000 --output matched.json`
- **Applicable when:** ANY two-arm architecture/encoder comparison where a behavioral gap (collision,
  avoidance, braking) is confounded by state-visitation and you must decide control-vs-selection without
  retraining (checkpoints valid). The canonical "is this the architecture or just which states it
  sampled?" guard — same discipline that resolved the d11 checkpoint-confound. Obs-reconstruction is
  V5-LIDAR-specific (port build_obs() + re-validate the gate for other obs contracts; reuse the
  reconstruct->validate->head-swap PATTERN). Promoted from d06-B1 (corrected_turn3_matched_state.py).

### `paired_flip_consistency_by_seed.py`
- **Description:** Paired per-episode FLIP CONSISTENCY denoiser. Given two arms (candidate vs
  anchor/champion) evaluated on IDENTICAL (paired) eval scenarios across seeds, enumerates the
  named scenario IDs each arm fails, computes per-seed GAIN (anchor-fail->cand-win) / LOSS flips,
  and tests whether the flips are CONSISTENT across seeds (same scenarios convert in all seeds =
  real per-density effect -> `CONSISTENT_SIGNAL`) or disjoint (lucky-seed resampling ->
  `RESAMPLING_NOISE`). On d11-B2: delta=0.04 +1.7 over champion = RESAMPLING_NOISE (zero shared
  gains, net flip -1/+5/+1); delta=0.16 = CONSISTENT_SIGNAL (shared gains {5,35}).
- **Usage:** `python autoresearch_round5a/tools/paired_flip_consistency_by_seed.py
  --cand-template '<.../seed_{seed}/density/intensity_{den}>' --anchor-template '<.../seed_{seed}/armA/density/intensity_{den}>'
  --seeds 1,2,3 --densities 0_04,0_16 --output flip.json` (templates carry the literal {seed},{den} tokens;
  the dir must hold steps_to_goal.npy + goal_positions.npy).
- **Applicable when:** before believing ANY small candidate-vs-anchor composite/per-density delta in a
  paired-scenario eval (single-knob A/B). Separates an invariant signal from seed luck. Verifies pairing
  (allclose goal_positions) automatically. Promoted from d11-B2 turn-1.

### `failure_mode_triage_by_density.py`
- **Description:** Per-episode FAILURE-MODE TRIAGE. Classifies every failed episode into collision
  (early trajectory-freeze AT obstacle-contact distance), stuck (early freeze FAR from any obstacle =
  control hang), or timeout (ran the full episode, never froze). For collisions reports contact distance
  at freeze, commanded planar speed final-window vs prior-window (braking read), mean decel. Reads
  ctrl_dt/robot_radius/obstacle-radius/episode_length from metrics.json env_config (de-hardcoded). On
  d11-B2 delta=0.16: pooled 67 collision / 2 stuck / 5 timeout, contact 0.61m, cmd-speed final 1.26 vs
  prior 1.18, decel -0.08 (no braking).
- **Usage:** `python autoresearch_round5a/tools/failure_mode_triage_by_density.py
  --eval-dirs '<.../seed_1/density/intensity_0_16>,<...seed_2...>,<...seed_3...>' --output triage.json`
- **Applicable when:** triaging WHY a nav policy fails on a density before deeper work -- separates contact
  collisions (margin/speed) from control-hang stalls from goal-pursuit timeouts. Front-end to
  `collision_avoidance_feasibility.py` / `velocity_field_decomposition_by_distance.py`. Promoted from d11-B2 turn-2.

### `goal_geometry_artifact_check.py`
- **Description:** GOAL-GEOMETRY SAMPLING-ARTIFACT guard. Bins episodes by initial goal distance and per
  bin reports success% AND mean path min-obstacle-clearance for FAILED vs SUCCESSFUL episodes. If failures
  are uniformly tight-clearance across all bins (success tracking clearance, not distance), a non-monotone
  success-by-distance bump is exposed as a sampling fluke, not a behavioral/distance effect. On d11-B2
  delta=0.16: the 88% bump at 15-20m is an artifact (fail-clearance uniformly ~0.62m across every bin).
- **Usage:** `python autoresearch_round5a/tools/goal_geometry_artifact_check.py
  --eval-dirs '<.../density/intensity_0_16>' --bins 0,5,10,15,20,25,30 --output geom.json`
- **Applicable when:** before attributing a binned-success (esp. success-by-distance) bump to behavior.
  Sibling of `two_arm_eval_provenance.py` -- both stop you believing a number that is a sampling fluke.
  Promoted from d11-B2 turn-2.

### `collision_avoidance_feasibility.py`
- **Description:** Kinematic COLLISION-AVOIDANCE FEASIBILITY test. For each contact collision, estimates
  the closed-loop loco layer's achievable deceleration/strafe EMPIRICALLY from the trajectory derivative,
  then tests whether a full-brake or max-rate-sidestep command issued at varying detection gaps would have
  avoided contact. Outputs the mechanistic binary `UNEXPLOITED_SPEED_CONTROL_LEVER` (avoidance was feasible,
  policy kept driving in) vs `PHYSICS_WALL` (no admissible avoidance). Reads geometry/dynamics from
  metrics.json env_config. On d11-B2 delta=0.16: decel 5.86-10.65 m/s^2, brake-stop ~0.12m at 1.2 m/s,
  100% brake-feasible at every detection gap (1-5m) -> UNEXPLOITED_SPEED_CONTROL_LEVER (the tail is a
  forward-speed-channel blind spot, not a physics ceiling).
- **Usage:** `python autoresearch_round5a/tools/collision_avoidance_feasibility.py
  --eval-dirs '<.../seed_1/density/intensity_0_16>,<...>' --detect-gaps 1,2,3,5 --output feas.json`
- **Applicable when:** ANY collision-dominated nav failure tail (any paradigm) where you must distinguish
  'the policy physically could not avoid this' from 'the policy left a forward-speed-modulation lever on
  the table'. Mechanistic complement to `avoidance_alignment_probe.py` (steering DIRECTION) -- this asks if
  ANY admissible command existed. Point-mass surrogate (a closed-loop counterfactual would verify). Promoted from d11-B2 turn-3.

### `privileged_feature_recoverability_from_lidar.py`
- **Description:** Deployability test for a privileged-critic / privileged-feature gain.
  Reconstructs the env's exact N-beam 360-deg LIDAR raycast (linspace(0,2pi,num_beams),
  circular obstacles r=`obstacle_radius`, capped at `max_range`) from a saved eval bundle's
  `obstacle_positions.npy` + `trajectories.npy`, and measures whether a privileged geometric
  feature (nearest-obstacle SIGNED CLEARANCE, the k=1 binding case) is RECOVERABLE from the
  deployed LIDAR observation at tight-gap decision states: correlation(true,lidar), aliasing
  error (mean/median/p90), recoverable-% / aliased-away miss-%, the very-tight (<0.6m) cut, and
  the analytic guaranteed-hit range from beam angular resolution. Heading-free (the 360-deg scan
  is heading-independent up to phase; phase-averaged over `--phases`). r~1.0 + ~0 aliasing + ~0
  miss => the privileged feature lives in the deployed sensor (a deployable lever, the privileged
  critic was only a training-time TEACHER), not a privileged-only ceiling.
- **Usage:** `python autoresearch_round5a/tools/privileged_feature_recoverability_from_lidar.py
  --eval-dir <single-density eval dir> --output out.json [--num-beams 64] [--max-range 10]
  [--obstacle-radius 0.3] [--tight 1.5] [--very-tight 0.6] [--step-sub 5] [--phases 6]`
- **Applicable when:** a privileged-critic / privileged-feature gain (asymmetric AC, privileged
  distillation) must be tested for DEPLOYABILITY — does the win transfer to the LIDAR-only
  student, or is it a privileged-only ceiling? Promoted from privileged_rl-B1 (reanalysis_turn_3.py;
  d0.16 critic-clearance gain shown r=1.0 recoverable from the 64-beam LIDAR => deployable lever).
  NOTE: measures the NEAREST (k=1) feature, which dominates the binding tight-gap decision;
  k>=2 is occlusion-bounded and not measured.

### `closing_speed_profile_by_obstacle_distance.py`
- **Description:** Obstacle-frame velocity diagnostic — bins COMMANDED vx (body-fwd) and
  REALIZED closing-speed (world-velocity component toward the nearest obstacle) by
  SURFACE-distance-to-nearest-obstacle, from a V5 density-sweep eval bundle. The
  obstacle-frame COMPLEMENT to `velocity_field_decomposition_by_distance.py` (goal-frame).
  Splits each density's samples at a configurable `--gate` radius into inside-gate vs
  outside-gate commanded-vx, so you can read whether a gated reward term induced
  ANTICIPATORY braking (outside its trigger) or only a last-moment REACTIVE transient.
- **Usage:** `python autoresearch_round5a/tools/closing_speed_profile_by_obstacle_distance.py
  --eval-dir <.../density> --output prof.json [--densities 0.16] [--gate 1.0]
  [--obstacle-radius 0.3] [--ctrl-dt 0.02] [--sentinel -999] [--bins 0,0.5,1.0,1.5,2.0,3.0,5.0] [--plot prof.png]`
  (run once per arm to compare arms).
- **Applicable when:** explaining a reactive-braking / closing-speed reward lever, or any
  "does the policy anticipate obstacles vs react at the last moment" question. Promoted from
  d10-B2 (closing-speed-commitment penalty: showed the policy braked OUTSIDE the 1.0 m gate
  yet did not cut terminal near-contact closing speed at the useful coefficient; only
  over-braking coefficients cut it, and those induced tip-over falls). Pair with
  `collision_reaction_geometry_by_density.py`. NOTE: the inside/outside-gate scalar is a
  convenience summary (bin-boundary rounded to whole bins); the per-bin arrays are exact.

### `matched_layout_failure_set_overlap.py`
- **Description:** Discriminates, for a single-axis sweep / A-B evaluated on IDENTICAL
  layouts (same eval seed across arms), whether a flat composite is a FIXED SHARED CEILING
  (the same hard layouts always fail) or a RESCUE/RUIN BALANCE (the knob trades WHICH layouts
  fail — a window-slide masquerading as a fix). Per density: per-arm failure counts +
  collision/fall split, pairwise Jaccard of failure sets, CORE(fail-at-all)/UNION(fail-at-any)
  ratio, baseline→arm rescue/new-failure turnover, and how the persistent-core layouts' failure
  MODE shifts along the swept axis. Verifies layouts match across arms (warns if not).
- **Usage:** `python autoresearch_round5a/tools/matched_layout_failure_set_overlap.py
  --arm k0.0=<.../k_0.0/seed_1/density> --arm k0.5=<.../k_0.5/seed_1/density> [... more --arm ...]
  --densities 0.16 --output overlap.json [--goal-radius 0.5] [--obstacle-radius 0.3]
  [--contact-dist 0.65] [--sentinel -999]` (first --arm = turnover baseline).
- **Applicable when:** a single-axis tuning sweep / A-B lands flat-to-modestly-up and you must
  separate a genuine density-invariant fix from a coverage window-slide. REQUIRES matched eval
  seeds across arms. Reading: core/union HIGH + same-mode core => shared coverage ceiling;
  core/union LOW + large turnover (rescues ≈ new failures) => rescue/ruin balance, flat composite
  is two effects cancelling. Promoted from d10-B2 (closing-speed penalty: core/union=0.12, 18
  rescued / 9 newly-ruined-into-falls k=0→k=0.5, net flat → REFUTED the shared-ceiling read).
  Pair with `collision_reaction_geometry_by_density.py` for the per-mode geometry.

### `frozen_ckpt_action_divergence.py`
- **Description:** Eval-time A/B action-divergence probe for two configs run on the
  SAME frozen checkpoint (det flags on). Stage 1: per-density divergence rate (% of
  frames where the two arms' velocity commands differ). Stage 2: on divergent frames,
  the steering-vector angle |Δθ| and magnitude ratio — separating "the knob changed
  the action's DIRECTION" from "cosmetically nudged it". Emits a COSMETIC vs
  MOVES_ACTION verdict hint.
- **Usage:** `python autoresearch_round5a/tools/frozen_ckpt_action_divergence.py --eval-dir <root> --arm-a <cfgA> --arm-b <cfgB> --output <out.json> [--tol 1e-6]`
- **Applicable when:** any eval-time A/B of two configs on one frozen policy (gating,
  action scaling, lookahead, obs-mask). Run it BEFORE trusting an outcome verdict:
  a high divergence rate with |Δθ|≈0 means the knob is cosmetic and cannot change
  outcomes (diagnosed pil_trajectory-B2's outcome-neutral clearance gate). Built from
  that experiment's gate_fire_all.py + |Δθ| probe (kkanbu-merged).

### `collision_commitment_probe.py`
- **Description:** Committed-vs-recoverable geometry for collision-dominated nav eval.
  Reconstructs collisions from trajectory + obstacle geometry (no LIDAR needed;
  collision = robot-obstacle center distance < r_obs+r_robot) and reports, at a
  moment-of-interest, frontal-cone clearance, closing speed, TTC, and time-gap-to-
  collision. Optional `--compare-arm` anchors the moment to the first frame an A/B
  knob fires (command divergence), testing whether a reactive knob even gets a chance.
- **Usage:** `python autoresearch_round5a/tools/collision_commitment_probe.py --eval-dir <root>/<arm> --output <cc.json> [--density intensity_0_16] [--obstacle-radius 0.3] [--robot-radius 0.3] [--ctrl-dt 0.02] [--cone-deg 30] [--compare-arm <root>/<baseline> --window-s 2.0]`
- **Applicable when:** a collision-dominated dense-OOD tail where you must separate
  "failure geometrically committed early" from "recoverable but the policy/knob did
  not act" (recurs across d07/d10/d11/pil_traj). pil_trajectory-B2: showed the gate
  fired EARLY (clearance 1.2m, TTC 1.6s) yet outcome-neutral → not late-fire.

### `path_quality_decomposition.py`
- **Description:** Over- vs under-commitment decomposition across a family of nav
  arms. Per arm/density: %steps in the low-clearance band (<0.2/0.4m) + median margin
  (over-commitment / corner-cutting), yaw sign-flip rate + RMS, median goal-bearing
  error + path efficiency (under-commitment / wander). Lets a commitment-horizon (or
  conversion-config) optimum be EXPLAINED — a genuine optimum shows both flanking modes.
- **Usage:** `python autoresearch_round5a/tools/path_quality_decomposition.py --eval-dir <root> --arms cfg1,cfg2,cfg3 --output <pq.json> [--obstacle-radius 0.3] [--robot-radius 0.3] [--ctrl-dt 0.02]`
- **Applicable when:** comparing a family of nav policies / conversion configs to
  locate AND explain a quality optimum (lookahead/commitment-horizon sweeps). On
  pil_trajectory-B2 it isolated lookahead=3 as the Pareto knee (lo5 over-commits into
  clutter, lo1 under-commits on goal-progress).

> **Held in scratchpad (NOT promoted, per kkanbu — earn generality on a 2nd use first):**
> d09-B3 mechanism analysis produced three candidates, all kept in
> `worktrees/d09/B3-E1/scratchpad/` until they recur on a different experiment:
> - `reanalysis_turn_1.py` — two-arm input-Jacobian GAIN-INFLATION comparator: per-output-ROW
>   (vx/vy/vyaw) + OPERATOR NORM (top singular value), on on-manifold demo states AND OOD
>   near-empty (LIDAR-zeroed) states, + a closed-loop rail-saturation-onset read from
>   episode_data/*.npz. On recurrence, SPLIT into `jacobian_gain_inflation_two_arm.py` (static
>   comparator) + `rail_saturation_onset_probe.py` (the closed-loop primitive, reusable alone).
> - `reanalysis_turn_2.py` — per-output-row Jacobian + opnorm DOSE TRAJECTORY across training
>   step-checkpoints, paired two-arm: "WHEN did a training-time intervention warp the policy, and
>   is the warp structural (from step-0) or dose-dependent?" Future name:
>   `jacobian_dose_trajectory_over_training.py`.
> - `reanalysis_turn_3.py` Part A — PER-CHANNEL MASKED operator-norm decomposition: opnorm with
>   one output row zeroed vs full vs a baseline floor — the necessary-AND-sufficient test for
>   "does ONE output channel carry the gain pathology?". Future name:
>   `jacobian_masked_channel_decomposition.py`. (Part B, a dt-kinematic closed-loop nav surrogate,
>   FAILED its validation gate — arm_off also railed — and is DROPPED, not held.)

### `paired_episode_kinematic_contrast.py`
- **Description:** Same-layout converted-episode mechanism probe for an A/B nav
  comparison. The eval seed fixes goals+obstacles so episode index i is the SAME scene
  across arms; this labels per-episode outcome (success/timeout/collision/fall from
  steps_to_goal + trajectory active-length + obstacle proximity), builds the set that
  CHANGED outcome (e.g. timeout->success), and contrasts heading-misalignment, commanded
  speed, and hover-fraction in the trapped window — plus a fall-vs-nonfall pre-termination
  speed-peak test. Isolates the kinematic mechanism on exactly the episodes that flipped.
- **Usage:** `python autoresearch_round5a/tools/paired_episode_kinematic_contrast.py --eval-dir <seed_dir> --arm-a <armA> --arm-b <armB> --density intensity_0_16 --output <paired.json> [--from-outcome timeout --to-outcome success --window 120 --hover-thresh 0.1]` (call once per seed dir; merge JSON to pool seeds)
- **Applicable when:** ANY A/B nav comparison on the standard eval npy layout where you
  want the kinematic mechanism (heading/speed/hover) behind an outcome shift, controlled
  for scene difficulty by same-layout pairing. On offline_rl-B2 it showed the c_reward
  tail gain is goal-COMMITMENT (c1 trap = hover 0.10 m/s, heading 1.59 rad off goal; c100
  = 0.89 m/s, 0.10 rad) not better avoidance, and that falls cluster on high speed peaks.

### `failure_mode_reallocation_by_scene_geometry.py`
- **Description:** Answers "WHERE in scene-geometry does a knob help vs hurt?" for an A/B
  nav comparison on fixed shared layouts. Gives (1) arm-wide dose-response over ALL episodes
  (hover/speed/goal-bearing-err — shows a shift is a population property, not win-selected),
  (2) the layout-matched outcome-transition matrix arm-a->arm-b on the SAME scenes, and (3)
  that transition split by LOCAL CORRIDOR CLUTTER (obstacles/m within --corridor-width of the
  straight start->goal segment, banded open vs cluttered) — separating commitment-into-open
  (rescue) from commitment-into-clutter (crash). Exposes failure-mode REALLOCATION a net
  composite hides.
- **Usage:** `python autoresearch_round5a/tools/failure_mode_reallocation_by_scene_geometry.py --eval-dir <seed_dir> --arms <a1,a2,a3> --arm-a <src> --arm-b <tgt> --density intensity_0_16 --output <realloc.json> [--corridor-width 1.0 --hover-thresh 0.1]` (call once per seed; merge to pool)
- **Applicable when:** a knob shifts behavior and you must know WHERE (clutter/scene
  geometry) it helps vs hurts rather than trusting net composite — the "genuine
  density-invariant competence vs a knob that just slides/trades the competence window"
  question. Cross-paradigm (RL / offline RL / PIL); recurs on any tail-vs-mid tradeoff.
  On offline_rl-B2 it showed c100 converts c1-timeout scenes ->success 27% in OPEN corridors
  but ->collision 25% in CLUTTERED corridors (explaining the seed-3 collision jump).

### `closed_loop_transition_jacobian_oscillation.py`
- **Description:** Structured-oscillator-vs-damped-tracker detector. Reconstructs the faithful
  75D obs at eval-VISITED states (LIDAR re-raycast + finite-diff heading + recorded action
  history), optionally CONDITIONED on failing/timeout episodes, and builds the reduced
  closed-loop transition Jacobian of a feedback channel z=[external_driver (e.g. heading-error
  obs dim), x0,x1,x2 = the output's action-history slots]: folds the policy input-Jacobian
  partials + the action-history roll + an empirically-estimated driver integrator (alpha).
  Per-state eigenvalues -> dominant |lambda|, fraction COMPLEX (oscillatory pair), fraction
  >=1. A complex pair near/above 1 in arm A but not B = a structured underdamped limit cycle;
  a real dominant eigenvalue = a damped / uncontrolled tracker, NOT an oscillator. Default
  channel = yaw (output_dim=2, driver_idx=1, hist-vyaw slots 68/71/74); flags override.
- **Usage:** `PYTHONPATH=<repo>/src:<round>/tools python autoresearch_round5a/tools/closed_loop_transition_jacobian_oscillation.py --checkpoint <.../checkpoints/best> --eval-dir <.../intensity_0_01> --output out.json [--condition timeout] [--num-samples 400] [--output-dim 2] [--driver-idx 1] [--hist-slots 68,71,74] [--ref-dist 15.0]`
- **Applicable when:** a control policy shows oscillation/dithering/chatter and you must decide
  whether it is a structured limit-cycle oscillator vs a damping-stripped / gain-collapsed
  tracker — at the policy's OWN visited (incl. off-manifold) states, not on the demo manifold.
  On d09-B4 the eigen-test found NO complex pair (frac_complex 0.000) -> killed the
  underdamped-oscillator hypothesis, redirecting to a damping-loss mechanism. lidar_attention
  students; CPU-only.

### `matched_state_gain_vs_manifold_distance.py`
- **Description:** Confound-control tool for "policy A vs policy B at visited states" claims.
  Evaluates a chosen input-Jacobian PARTIAL (e.g. goal->yaw gain "2:1", or yaw momentum
  "2:74") for SEVERAL checkpoints on ONE SHARED POOL of eval-visited states, bins the shared
  states by kNN distance to the demo support (continuous off-manifold coordinate), and
  reports/plots partial(distance) per checkpoint. Enforces the discipline that you must NOT
  compare policy-A-at-its-own-states vs policy-B-at-its-own-states (a state-selection
  confound): a real policy-specific effect separates ACROSS THE SAME x-axis; a confound
  collapses when both nets are read on the same states.
- **Usage:** `PYTHONPATH=<repo>/src:<round>/tools python autoresearch_round5a/tools/matched_state_gain_vs_manifold_distance.py --checkpoints ON=<.../on/best>,OFF=<.../off/best> --eval-dirs <ON intensity>,<OFF intensity> --demo <demos.hdf5> --partial 2:1 --output out.json --plot grad.png [--num-samples 700] [--clearance-floor 1.5] [--n-bins 6]`
- **Applicable when:** any gain-collapse / sensitivity-shift / OOD-competence claim comparing
  policies at the states they visit (the visited-state distributions almost always differ).
  Also accepts multiple checkpoints of the SAME run (best vs an intermediate step) to fold in
  the early-stop control. On d09-B4 it REVERSED a turn-2 "gain collapse" (a state-selection
  artifact): at matched states ON had HIGHER goal-gain but ~7x LOWER yaw momentum/damping than
  OFF — the real signature. lidar_attention students; CPU-only.

### `early_stop_vs_undertraining_confound.py`
- **Description:** Resolves "intrinsic harm vs undertraining" when an arm early-stops sooner
  than baseline. From two `training_summary.json` files it checks (1) does the early arm's val
  PLATEAU (tail not appreciably below its best) with a persistent loss-floor GAP it cannot
  cross, and (2) the load-bearing fact: read the baseline's val loss AT the early arm's
  stopping step (matched budget) — if baseline-at-budget already BEATS the early arm's best
  floor, the deficit is NOT undertraining. Verdict = intrinsic_to_intervention iff both hold;
  else undertraining_not_excluded (stated as an open confound, not swept away).
- **Usage:** `python autoresearch_round5a/tools/early_stop_vs_undertraining_confound.py --early-summary <.../on/training_summary.json> --baseline-summary <.../off/training_summary.json> --output out.json [--plateau-frac 0.2] [--plateau-tol 0.02]`
- **Applicable when:** any A/B comparison where the arms trained different step counts and you
  must attribute the gap to the intervention vs the budget. Paradigm-agnostic (any
  training_summary.json with a val_loss history). Pair with
  matched_state_gain_vs_manifold_distance.py (passing the baseline's intermediate-step
  checkpoint) to also show the baseline-at-budget behaves healthily. On d09-B4 it returned
  intrinsic_to_intervention: OFF@180k val 2.53e-4 beats ON best floor 4.50e-4 (1.78x), ON
  plateaued, persistent gap.

### `ppo_reward_curve_instability_probe.py`
- **Description:** Parses PPO training SLURM `.out` logs (the `Step: N | Reward: R ± S`
  progress lines the navigation trainer prints) and computes the training-STABILITY
  signature: peak-reward step as a fraction of the run (undertrained-vs-converged eval
  ckpt), reward early-third vs late-third trend (converged-then-degraded?), and the
  late/early reward-STD ratio (variance BLOWUP — the discriminator that separates a
  genuine optimization instability from a shaped-reward mean-shift bookkeeping artifact).
  Run it over a swept knob's arms to read a DOSE-RESPONSE (is the std-blowup monotone in
  the knob?). Heuristic flags: variance_blowup (std_ratio>1.25), reward_degraded,
  peak_undertrained_risk (peak<10% of run). On d10-B3 k-sweep (seed_1): k0.25 ratio 0.84 /
  k0.5 0.90 (stable) vs k1.0 1.62 + reward trend −28.6 (dose-dependent instability);
  k1.0 reproducible across 3 seeds (×1.62/1.48/1.74).
- **Usage:** `python autoresearch_round5a/tools/ppo_reward_curve_instability_probe.py
  --logs '<logdir>/<stream>-B<N>_train_s*_k1.0_*.out' '<logdir>/..._k0.5_*.out' --output instab.json`
  (each `--logs` arg is a file or glob; `--eval-dir <dir>` is accepted as an alias that
  globs `*train*.out` from a directory).
- **Applicable when:** a reward-shaping or hyperparameter experiment shows a peak-then-degrade
  training curve, or you suspect the eval-used reward-max checkpoint is undertrained/destabilized
  rather than the honest best-achievable policy — i.e. before trusting a FALSIFIED verdict that
  might be a checkpoint-selection or optimization-stability artifact. NOTE: the brake-onset-clearance
  -by-outcome metric and the matched-layout outcome-label derivation from d10-B3 were NOT promoted
  (folded-in scope of `braking_curve_and_speed_floor_probe.py` and `matched_layout_failure_set_overlap.py`
  respectively); see d10/B3-E1 scratchpad reanalysis_turn_{1,2}.py if you need them.

### `gated_label_footprint_by_clearance.py`
- **Description:** TRAIN-side footprint diagnostic for a clearance/inverse-TTC-GATED BC-LABEL
  relabel lever. Loads the real DAgger/BC buffer (.npz `obs`+`lab`), applies the experiment's
  OWN immutable relabel gate, and measures the softened-minus-identity label delta vs TRUE
  surface clearance. KEY MOVE: separates the SIGMOID-NEVER-ZERO `frac_softened` artifact (a
  smooth gate is >0 everywhere, so it counts any forward state and OVERSTATES the footprint)
  from the NON-TRIVIAL footprint (|label delta| above a threshold), and reports where the real
  softening mass lives by clearance bin. On d11-B3 it caught the lever's real footprint being
  0.0031 (0.31%) not the reported 0.537 (52%): mean |delta| just 0.0157 m/s even in the closest
  [0,0.3m) clearance bin — explaining why the cleanly-fit relabel produced no closed-loop braking.
- **Usage:** `PYTHONPATH=<worktree>/src python autoresearch_round5a/tools/gated_label_footprint_by_clearance.py --buffer <.../dagger_buffer.npz> --kappa 0.85 --max-velocity 1.5,0.8,1.2 --output footprint.json [--plot p.png] [--relabel-module navigation.training.dagger_distill.vx_relabel] [--nontrivial-thresh 0.02] [--action-channel 0]`
- **Applicable when:** validating whether a soft-gated BC-LABEL (or reward) relabel lever actually
  perturbs the training target where it claims to, vs being a near-identity transform inflated by a
  sigmoid-never-zero `frac_softened` — i.e. before believing a "lever is provably active" claim that
  rests on a smooth-gate fire fraction. Needs a `relabel_vx(obs,lab,kappa,maxv)->(lab_new,factor)` +
  `inverse_ttc_from_obs(...)` module (the experiment's own gate). Pair with
  `gate_calibration_gap_train_vs_deploy.py` and `deployed_speed_by_inverse_ttc_gate_firing.py`.

### `gate_calibration_gap_train_vs_deploy.py`
- **Description:** CALIBRATION-GAP diagnostic — is a thresholded/gated lever's centre calibrated
  to where the DATA lives, or to an external (kinematic) number landing in the extreme tail? Builds
  a side-by-side inverse-TTC (rate-of-closure / surface clearance) distribution/CDF of the TRAINING
  buffer (.npz obs+lab; closing from commanded label + nearest LIDAR beam) vs DEPLOYMENT-at-failure-
  density rollouts (trajectories+obstacle_positions; world-frame closure), consistent geometric
  definition both sides. Reports deployment mass above the gate centre + buffer support there, and
  the gate centre that would give the buffer a target footprint + whether those elevated states are
  genuine near-contact or open space. On d11-B3: gate centre 5.0/s sat at ~the 99th pct of BOTH
  distributions (native p99=1.73); the two CDFs nearly overlap; a recalibrated centre (~1/s) targets
  near-contact (60% <0.6m) not open space — but the anticipatory band is starved regardless, naming
  the fork: coverage-density fix vs invariance-by-construction.
- **Usage:** `python autoresearch_round5a/tools/gate_calibration_gap_train_vs_deploy.py --buffer <.../dagger_buffer.npz> --eval-dir <.../kappa_X/density> --density 0.16 --gate-centre 5.0 --output gap.json [--plot gap.png] [--footprint 0.05] [--near-contact 0.6] [--max-velocity 1.5,0.8,1.2]`
- **Applicable when:** a gated/thresholded lever (clearance/TTC braking gate, reward trigger, switch
  threshold) is set from a kinematic/external constant and you need to know whether it lands where the
  training AND deployment data actually have mass — and whether recalibrating it helps or the lever is
  uncalibratable from the available coverage (pointing to an invariance-by-construction lever instead).

### `deployed_speed_by_inverse_ttc_gate_firing.py`
- **Description:** DEPLOYMENT-side reactive-braking diagnostic — bins deployed commanded FORWARD speed
  by live INVERSE-TTC (rate-of-closure / surface clearance, not raw distance) reconstructed GEOMETRICALLY
  from a V5 density-sweep bundle (trajectories+obstacle_positions+commands; NO LIDAR/obs needed),
  optionally contrasts two arms, and reports the FREQUENCY of gate-firing (inverse-TTC>centre) states in
  deployment. Forward-speed sign AUTO-DETECTED (some evaluators log cmd_vx negated). Inverse-TTC complement
  to the distance-binned `closing_speed_profile_by_obstacle_distance.py`. On d11-B3: gate-firing states
  were only ~0.3% of active delta=0.16 steps and the softened arm was NOT slower there (both ~0 m/s,
  last-moment) — the relabel did not reshape the deployed reactive map where the gate had to fire.
- **Usage:** `python autoresearch_round5a/tools/deployed_speed_by_inverse_ttc_gate_firing.py --eval-dir <.../kappa_X/density> [--baseline-dir <.../kappa_1.00/density>] --density 0.16 --gate-centre 5.0 --output out.json [--plot out.png] [--robot-radius 0.3] [--obstacle-radius 0.3] [--ctrl-dt 0.02]`
- **Applicable when:** explaining a clearance/inverse-TTC-gated reactive-braking lever, or any "does the
  deployed policy condition forward speed on live time-to-collision, and how often does it even enter the
  gate region?" question on a V5 density-sweep eval bundle. Pair with the two train-side tools above.

### `embedding_geometry_recoverability_ab.py`
- **Description:** A/B-pair embedding probe — does a representation change (two
  matched checkpoints) destroy or preserve LINEAR decodability of safety-relevant
  geometry from the policy's 128-d core embedding? Feeds IDENTICAL re-raycast LIDAR
  obs (from eval-rollout poses) to both LIDAR-Attention checkpoints via the
  param-free `return_embedding=True` tap; trains matched ridge probes for test-R^2 of
  {min-beam clearance, front-sector clearance, nearest-obstacle distance, obstacle
  count, density bin}, plus a raw-LIDAR baseline and a per-density centroid
  cosine-collapse metric. Carries a reusable orbax CPU-restore recipe
  (`metadata().item_metadata.tree` + `RestoreArgs(np.ndarray)`) for these BC ckpts.
- **Usage:** `PYTHONPATH=<worktree>/src python autoresearch_round5a/tools/embedding_geometry_recoverability_ab.py --ckpt-a <bestA> --ckpt-b <bestB> --eval-dir <density_sweep_dir> --output <out.json> [--label-a aux --label-b noaux] [--per-density 600] [--plot <png>]`
- **Applicable when:** explaining WHY an A/B representation result moved at the
  embedding level — does an auxiliary/regularizer strip a safety-relevant geometric
  feature the policy needs, vs a matched baseline (the coverage-vs-invariance
  question; complements the single-input `privileged_feature_recoverability_from_lidar.py`).

### `braking_law_proximity_response_ab.py`
- **Description:** Behavioral A/B braking-law / proximity-response curve. Pure NumPy
  over the V5 evaluator rollouts (commands/trajectories/obstacle_positions/rewards/
  steps_to_goal). Plots commanded vx (braking), |vyaw| (steering), and actual speed
  vs nearest-obstacle EDGE-clearance bins for two arms on identical bins, plus
  danger-zone occupancy and closing-speed-at-collision distributions. An INVERTED
  braking law (peak vx at the closest bin) + low near-obstacle steering is the
  signature of a policy that cannot read proximity.
- **Usage:** `python autoresearch_round5a/tools/braking_law_proximity_response_ab.py --eval-dir-a <armA_sweep> --eval-dir-b <armB_sweep> --output <out.json> [--label-a aux --label-b noaux] [--plot <png>]`
- **Applicable when:** an A/B nav result is collision-dominated and you need to show
  (or refute) that one arm fails to decelerate/steer near obstacles — turns a
  representational/score gap into a behavioral mechanism. Behavioral counterpart to
  `embedding_geometry_recoverability_ab.py`.

### `probe_erosion_curve_over_training.py`
- **Description:** WHEN during training a competence forms or erodes — runs a fixed
  linear probe (default nearest-obstacle clearance) across a run's intermediate step
  checkpoints, plotting probe test-R^2 vs training step against an optional reference
  checkpoint. Identical obs across all steps. Discriminates born-collapsed vs gradual
  erosion vs late catastrophic collapse, and exposes whether a val-loss-selected
  `best/` checkpoint sits in a collapsed regime (selection metric blind to the probed
  competence).
- **Usage:** `PYTHONPATH=<worktree>/src python autoresearch_round5a/tools/probe_erosion_curve_over_training.py --checkpoints-dir <run>/checkpoints --eval-dir <density_sweep_dir> --output <out.json> [--ref-ckpt <baseline_best>] [--target nearest_obstacle_dist] [--per-density 300] [--plot <png>]`
- **Applicable when:** you have intermediate checkpoints and want the SHAPE of a
  representational change over training, or to show a val-loss-selected checkpoint
  missed a peak in a closed-loop-relevant competence.

### `aux_invariance_safety_feature_entanglement.py`
- **Description:** Design discriminator for invariance-auxiliary streams (d08/d09):
  is the auxiliary's invariance objective geometrically ENTANGLED with the
  safety-relevant feature (fundamentally incompatible at the DATA level), or does it
  just share a gradient budget (fixable by decouple/down-weight/schedule)?
  Retraining-free: reconstructs the invariance TARGET (anchor-vs-perturbed-positive
  embedding displacement Δe that the contrastive loss drives to 0) on a HEALTHY
  baseline embedding, fits the safety-feature probe axis ŵ, and reports mean
  |Δfeature| induced by the perturbation, the fraction of Δe energy along ŵ, and
  corr(Δe·ŵ, Δfeature). HIGH corr + small frac => narrow, identifiable data-level
  entanglement (fix with a feature-preserving perturbation); LOW corr => coexist
  (fix by reweight/schedule/stop-grad).
- **Usage:** `PYTHONPATH=<worktree>/src python autoresearch_round5a/tools/aux_invariance_safety_feature_entanglement.py --healthy-ckpt <noaux_best> --eval-dir <density_sweep_dir> --output <out.json> [--aux-ckpt <aux_best>] [--perturb-density 0_04] [--n-pairs 1500] [--perturb-fn perturb_obstacle_count] [--plot <png>]`
- **Applicable when:** deciding whether an invariance-auxiliary stream's failure is a
  fixable scheduling/decoupling issue or a fundamental data-construction conflict
  (the d08/d09 design verdict). Requires the stream's augmentation fn in its
  `--raycaster-module` (default `navigation.imitation.contrastive.count_perturbation`).

### `shaping_coefficient_gradient_probe.py`
- **Description:** Cross-arm falsifier for a SINGLE swept reward-shaping coefficient:
  is the term LOAD-BEARING or DECORATIVE-AT-THE-COMPOSITE-OPTIMUM? Given the eval
  bundles for several coefficient arms (weak->strong), it measures (1) the MECHANISTIC
  GRADIENT the term is meant to bend — by default the braking curve, commanded planar
  speed binned by surface clearance to the nearest obstacle at the tail density, with a
  `slope` = near-bin minus far-bin (a real braking lever makes this negative and
  DEEPENING as the coefficient rises); and (2) a TRADE-OFF LEDGER from each arm's
  metrics.json (tail vs mid-band success/coll/fall). VERDICT: `DECORATIVE_AT_OPTIMUM`
  (slope ~flat at every strength — composite-best arm's footprint ~zero, the win came
  from the rest of the recipe), `LOAD_BEARING` (slope deepens monotonically AND tail
  improves without mid-band regression), or `OVER-APPLIED_TRADE` (slope deepens but
  tail gain < mid-band loss — term works but composite prices it out). The
  coefficient-SWEEP complement to `braking_curve_and_speed_floor_probe.py` (single-arm
  curve) and `deployed_speed_by_inverse_ttc_gate_firing.py` (gate-fire frequency) — it
  asks the cross-arm "load-bearing vs decorative" question they cannot answer alone.
- **Usage:** `python autoresearch_round5a/tools/shaping_coefficient_gradient_probe.py --eval-dirs '<arm_c2>/density,<arm_c5>/density,<arm_c10>/density' --labels '2.0,5.0,10.0' --tail-density 0_16 --midband-densities 0_04,0_08 --output gradient.json [--seeds 1] [--clearance-bins 0.0,0.5,1.0,1.7,2.7,99] [--plot grad.png]` (an `--eval-dirs` entry containing the literal `{s}` is seed-expanded via `--seeds`).
- **Applicable when:** any experiment that adds ONE swept reward-shaping coefficient
  and reports a composite move, and you must decide whether the term is responsible for
  the move or merely decorative at the winning coefficient. Promoted from d06-B2
  (inverse-TTC braking penalty — verdict DECORATIVE_AT_OPTIMUM: flat slope at all
  strengths, tail gain +3pp < mid-band loss +8.5pp as coeff 2->10).

### `paired_flip_correction_geometry.py`
- **Description:** Mechanism probe for a filter/aux-head/gated-module intervention on a
  FROZEN nav policy vs a MATCHED-LAYOUT baseline: explains HOW the intervention converts
  collisions into successes. On matched layouts it geometrically reclassifies outcomes,
  finds collision->success FLIP episodes, and for each measures clearance GAIN at the
  baseline-offending obstacle, the path-divergence ONSET distance (how early the
  correction starts), and approach-window |vyaw| & vx deltas — distinguishing
  earlier-gentler-steer (positive gain, early onset, LOWER |vyaw|) from late-panic-swerve
  (high |vyaw| near contact) from global-brake (large negative vx). Complements
  `collision_geolocation_paired_contrast.py` (WHERE collisions move) by characterizing
  the KINEMATIC SIGNATURE of the wins. (Note: in pure-pursuit unicycle paradigms emitted
  vy==0, so lateral correction is realized via vyaw + path geometry — measured
  geometrically, not from a vy channel.)
- **Usage:** `python autoresearch_round5a/tools/paired_flip_correction_geometry.py --arm-a-eval <intervention_eval> --arm-b-eval <matched_baseline_eval> --densities 0.12,0.16 --output flip_geom.json [--contact-dist 0.6] [--goal-radius 0.5] [--divergence-thresh 0.15] [--approach-window 80]`
- **Applicable when:** any matched-layout paired nav A/B where you must explain the
  POSITIVE mechanism of an intervention (not just that it helped). Promoted from
  pil_trajectory-B3 (reanalysis_turn_1.py — nudge head: early gentle steer, +0.24m
  clearance on flips, frac>0=1.00, onset 2.5-4.5m out, LOWER |vyaw| than baseline).

### `paired_residual_failure_taxonomy.py`
- **Description:** Localizes WHERE a matched-layout intervention's residual failure lives,
  separating three mechanisms that all look like "still collides": (1) NON-ENGAGEMENT
  (same obstacle, clearance delta ~0 — module silent here); (2) MAGNITUDE/MARGIN CEILING
  (same obstacle, delta positive-but-sub-threshold); (3) WRONG-DIRECTION/DISPLACED-CONFLICT
  myopia (cleared baseline's obstacle, hit a DIFFERENT neighbor). Also splits CHURN
  (baseline-clean->arm-collides) into tipped-near-miss vs steered-into-fresh, and runs a
  "room existed" corridor test (gap to nearest neighbor > 2*contact => passable corridor,
  i.e. NOT a packed-space dead-end). The split forks the next lever:
  (1)->widen engagement/supervision, (2)->more authority, (3)->multi-obstacle awareness.
- **Usage:** `python autoresearch_round5a/tools/paired_residual_failure_taxonomy.py --arm-a-eval <intervention_eval> --arm-b-eval <matched_baseline_eval> --densities 0.12,0.16 --output residual_taxonomy.json [--contact-dist 0.6] [--corridor-mult 2.0] [--near-miss 1.0]`
- **Applicable when:** a collision-dominated matched-layout A/B helps overall but leaves a
  residual, and you must say WHY the residual survives (hence what to fix next). Promoted
  from pil_trajectory-B3 (reanalysis_turn_2.py — 75-90% same-obstacle non-engagement
  (delta~0), 10->25% wrong-direction myopia scaling with density, 67% passable corridor).

### `offline_gate_firing_reconstruction.py`
- **Description:** For a GATED-MODULE intervention, decides on the residual collisions
  whether the failure is a GATE-CALIBRATION miss (gate never fired on the offending
  obstacle) vs HEAD-SATURATION (gate DID fire but the module output stayed silent). It
  RECONSTRUCTS the danger-window gate purely from logged geometry (NO eval re-run, NO
  retraining): robot heading from path motion (valid for unicycle pure-pursuit, emitted
  vy==0), relative bearing to each obstacle, gate "fired" if the offending obstacle was in
  the forward +-(--cone-deg) cone within --danger-range surface distance at any approach
  step. Reports a flip positive-control (gate-fire rate on collision->success episodes).
  Best used WITH `paired_residual_failure_taxonomy.py`: a fired gate + near-zero clearance
  delta on the same-obstacle residual set is the clean head-saturation signature, which
  forks the next experiment (gate-trigger vs head-output). Gate params default to the
  pil_trajectory-B3 nudge head (forward half-cone ~45deg, 3.0m surface trip).
- **Usage:** `python autoresearch_round5a/tools/offline_gate_firing_reconstruction.py --arm-a-eval <gated_eval> --arm-b-eval <matched_baseline_eval> --densities 0.12,0.16 --output gate_recon.json [--cone-deg 45] [--danger-range 3.0] [--obs-radius 0.3] [--contact-dist 0.6]`
- **Applicable when:** ANY gated/conditional-module intervention whose residual you must
  attribute to gate-coverage vs module-output, without re-running instrumented eval.
  Promoted from pil_trajectory-B3 (reanalysis_turn_3.py — gate fired on 100% of
  same-obstacle residuals (18/18, 27/27) => HEAD-SATURATION, not gate miss; the next lever
  is head supervision/capacity, not the gate).

### `cross_seed_replication_harness.py`
- **Description:** Checks whether a matched-layout paired MECHANISM signal replicates
  across training seeds (a separate concern from any single probe). Given several per-seed
  intervention eval roots + ONE matched baseline, it recomputes per seed per density the
  FLIP clearance gain (mean + frac>0) and the SAME-obstacle RESIDUAL clearance delta
  (mean + frac>0). A mechanism that holds frac>0 ~= 1.0 on flips and ~0 residual delta
  across every seed is real and reportable; one that swings sign by seed is noise.
- **Usage:** `python autoresearch_round5a/tools/cross_seed_replication_harness.py --arm-seed-evals <s1_dir>,<s2_dir>,<s3_dir> --baseline-eval <matched_baseline_eval> --densities 0.16 --output replication.json [--contact-dist 0.6] [--goal-radius 0.5]`
- **Applicable when:** confirming a paired geometric mechanism signal is seed-robust before
  writing it into a card (R5a 4.4 requires 3-seed confirmation). Promoted from
  pil_trajectory-B3 (reanalysis_turn_3.py — flip gain frac>0=1.00 all 3 seeds; residual
  delta ~0 all 3 seeds: mechanism seed-robust).

### `sustained_vs_peak_realized_decel.py`
- **Description:** Distinguishes a GENUINE physical brake ceiling (the frozen locomotion
  layer delivers ~0 SUSTAINED deceleration near contact) from the optimistic point-mass
  "brake-feasible" verdict that `collision_avoidance_feasibility.py` computes off PEAK
  single-step decel. Reconstructs each contact collision from robot/obstacle geometry (no
  LIDAR needed) and reports, over the final `--window-s` before contact: SUSTAINED (median)
  realized decel, PEAK realized decel, speed-at-contact, the fraction of approaches with
  effectively NO braking, and implied stop distances. Load-bearing read: if PEAK decel is
  several m/s² (so a point-mass tool says "unexploited lever") but SUSTAINED is ~0 and
  speed-at-contact is ~cruise, the failure is a frozen-loco brake CEILING, not a policy
  speed-control lever. On privileged_rl-B2 δ0.16: sustained median −0.21 m/s², 90% no-braking,
  speed@contact 1.40 m/s → verdict SUSTAINED_BRAKE_CEILING (while the peak-decel feasibility
  tool called it feasible).
- **Usage:** `python autoresearch_round5a/tools/sustained_vs_peak_realized_decel.py --eval-dirs '<.../seed_1/.../intensity_0_16>,<.../seed_2/...>' --output decel.json [--window-s 0.5] [--ctrl-dt 0.02] [--robot-radius 0.3] [--obstacle-radius 0.3] [--ref-speed 1.26] [--assumed-decel 1.64] [--no-brake-thresh 0.3]`
- **Applicable when:** ANY collision-dominated nav tail where a point-mass feasibility tool
  reports "brake-feasible / unexploited lever" and you must check whether the closed-loop
  frozen loco actually SUSTAINS that decel — the correction that separates a physical ceiling
  from a policy lever. Reads the standard V5 main.py-evaluate bundle. Promoted from
  privileged_rl-B2 turn-1. Pair with `commitment_horizon_vs_gate_placement.py`.

### `commitment_horizon_vs_gate_placement.py`
- **Description:** Answers "is a gated reactive-braking reward term placed DOWNSTREAM of the
  point of no return (inert by construction), or upstream where it could change the outcome?"
  For each reconstructed contact collision, given an assumed sustained decel `a`, computes the
  COMMITMENT HORIZON = the surface clearance at which stopping first becomes kinematically
  infeasible (v²/2a > remaining clearance), then compares it to a candidate reward-gate radius
  `--gate`: reports the commitment-clearance distribution, the fraction of collisions ALREADY
  committed by the time the gate fires, the fraction whose commitment horizon lies OUTSIDE the
  gate (gate downstream of the decision point), and speed/stop-distance at gate-entry. Sweep
  several `--decels` to bound the horizon. On privileged_rl-B2 δ0.16: at a=1.64 m/s² the
  commitment clearance was ~0.47m but the gate fired at 0.30m → 84% already committed at
  gate-entry (gate_inert_by_construction=True); at optimistic a=3.10, 35%.
- **Usage:** `python autoresearch_round5a/tools/commitment_horizon_vs_gate_placement.py --eval-dirs '<.../seed_1/.../intensity_0_16>,<...>' --gate 0.30 --decels 1.64,3.10 --output commit.json [--ctrl-dt 0.02] [--robot-radius 0.3] [--obstacle-radius 0.3]`
- **Applicable when:** VETTING (before OR after a run) any proposed gated reactive-braking
  reward term / TTC-gate / clearance-gate on a collision-dominated tail — the single most
  reusable diagnostic for that class of proposals: if the gate sits inside the commitment
  horizon it is inert by construction and the lever must move upstream (approach-speed prior).
  More general than `collision_commitment_probe.py` (single moment-of-interest geometry); this
  sweeps the kinematic-feasibility horizon against d_gate. Reads the standard V5 main.py-evaluate
  bundle. Promoted from privileged_rl-B2 turn-3.

### `gate_conditioned_commanded_vs_realized_brake.py`
- **Description:** Command-vs-absorb probe on a frozen-loco stack — does a commanded brake
  actually reach the world? For a PLUGGABLE conflict gate (`--gate cone` = C3BF collision-cone,
  `--gate invttc` = inv_ttc>=thresh, `--gate range` = surface-clearance<=thresh), reconstructed
  from `trajectories.npy`/`obstacle_positions.npy`/`commands.npy`, it reports per density (split
  by episode outcome): (A) COMMAND-VS-ABSORB — commanded body-frame vx in firing vs non-firing
  steps and the REALIZED world speed in each; if cmd_vx collapses toward/below 0 in firing steps
  but world speed stays at cruise, the frozen loco is NOT absorbing the brake (headroom upstream
  in locomotion). (B) STRUCTURALLY-UNSTOPPABLE FRACTION — per firing, surface-clearance <
  v²/(2·a_max); separates 'structurally unstoppable geometry' from 'policy never commanded the
  brake'. Pass the EMPIRICAL sustained decel (from `sustained_vs_peak_realized_decel.py`) as
  `--a-max`, not a borrowed constant. On pure_rl-B2 δ0.16 (a_max=0.7): brake commanded in ~47%
  of cone-firing steps yet world speed stayed 1.49 vs 1.55 non-firing (loco does not land it);
  unstoppable fraction 0.861 (fail-eps 0.911), climbing from δ0.12's 0.745 → the frozen-loco
  brake ceiling, NOT a policy failure to command.
- **Usage:** `python autoresearch_round5a/tools/gate_conditioned_commanded_vs_realized_brake.py --eval-dirs '<.../seed_1/.../density>,<.../seed_2/.../density>' --densities 0.12,0.16 --gate cone --a-max 0.7 --output cva.json [--plot cva.png] [--gate-thresh 1.0] [--brake-thresh 0.3] [--robot-radius 0.3] [--obstacle-radius 0.3] [--ctrl-dt 0.02]`
- **Applicable when:** evaluating ANY braking / closing-speed / TTC / cone-gated reward term or
  policy on the frozen-loco stack, to decide whether the OOD-tail failure is 'policy never
  commanded the brake' vs 'commanded brake not landed by the frozen loco' (headroom upstream).
  Complements `sustained_vs_peak_realized_decel.py` (which measures the achievable decel) and
  `commitment_horizon_vs_gate_placement.py` (gate placement vs commitment horizon): this one
  conditions commanded-vs-realized control on the gate firing. Reads the standard V5
  main.py-evaluate bundle. Promoted from pure_rl-B2 turn-3 (gate reconstruction abstracted to a
  pluggable mask per kkanbu; the sustained-decel and closing-speed angles were left to existing tools).

### `rollout_outcome_velocity_signature.py`
- **Description:** Reconstructs per-episode outcome {success, collision, timeout} for a
  V5 density-sweep from the SAVED rollouts (trajectories/commands/obstacle_positions/
  steps_to_goal.npy — no re-eval, no checkpoint reload; validated against metrics.json
  within 1-2pp), then reports the per-class velocity-field + path-geometry signature
  (vx, |vyaw|, vyaw sign-change churn, circuitousness=path/straight, frac_closed,
  nearest-obstacle-at-termination, stall detection) + the collision:timeout ratio.
- **Usage:** `python autoresearch_round5a/tools/rollout_outcome_velocity_signature.py --eval-dir <.../seed_1/density | .../intensity_0_16> [--density all|0.16] [--coll-dist 0.6] --output sig.json`
- **Applicable when:** splitting a V5 sweep's failures into the SHARED locomotion-limited
  "frozen-brake" collision ceiling (heading-aligned near-full-speed drive-in: high vx at
  contact, low churn) vs a PARADIGM-SPECIFIC stall/timeout mode (vx collapse, high vyaw
  sign-change churn, sits in open clearance, no contact). Introduced pil_control-B2
  mechanism analysis (separated the ~28% frozen-brake collisions from the ~10% BC
  turn-and-crawl timeout stalls). Requires the evaluator to have saved per-episode arrays
  (unified `main.py evaluate` writes them under each `intensity_<d>/`).

### `demo_coverage_action_conditional.py`
- **Description:** Over a V5 demo HDF5 (BC/PIL/offline), computes (1) whole-manifold action
  sanity incl. whether vy is identically 0 (no lateral DOF), (2) the JOINT conditional
  action distribution p(action | nearest-LIDAR-clearance bin × heading-error bin) with
  per-bin occupancy / brake fraction / hard-turn fraction / brake&hard-turn co-occurrence,
  and (3) an ENCLOSURE metric (fraction of the 64-beam LIDAR arc blocked within a radius)
  with tail percentiles + pocket occupancy. Detects a bimodal escape maneuver in the
  tight+large-heading bin. Fast contiguous-chunk sampling (scattered HDF5 indexing is slow).
- **Usage:** `python autoresearch_round5a/tools/demo_coverage_action_conditional.py --demo-hdf5 <demos.hdf5> --output demo_cov.json [--sample 200000] [--lidar-slice 2:66] [--num-beams 64] [--max-range 10] [--heading-dim 1]`
- **Applicable when:** a BC/PIL/offline stream whose tail failure you suspect is a
  demonstrator-COVERAGE or action-DISTRIBUTION issue — operationalizes coverage-vs-competence
  so a mechanism story can't conflate them. Introduced pil_control-B2 (found the escape turn
  is a demonstrated-but-BIMODAL ±0.75 "left-or-right" maneuver that a deterministic BC head
  mode-averages toward 0, and that δ0.04 demos essentially never manufacture a surrounded pocket).

### `clearance_stratified_margin_thinning_vs_window_slide.py`
- **Description:** Champion-validation probe — is a two-arm success gain a REAL
  low-margin-tail mechanism (intervention thins the knife-edge clearance mass,
  robot enters obstacle proximity slower/with more clearance) or a distributional
  WINDOW-SLIDE (whole clearance distribution translates)? On byte-identical eval
  layouts it bins every episode by BASELINE (arm-a) min-clearance quintile and
  reports the PAIRED per-quintile change in min-clearance and speed-at-min-clearance
  arm-a→arm-b, the outcome-flip counts, and a "silence check" on comfortable
  episodes. Mechanism = Δ localizes to low-clearance bins + ~0 on comfortable bins +
  flips traceable to geometry change; window-slide = whole distribution (incl.
  comfortable) shifts. Geometry-only (trajectories + obstacle_positions +
  steps_to_goal); NO obs/LIDAR, NO re-eval. Optional joint-density plot.
- **Usage:** `python autoresearch_round5a/tools/clearance_stratified_margin_thinning_vs_window_slide.py --eval-a <baseline_root> --eval-b <candidate_root> --density 0.16 --output out.json [--plot out.png] [--obstacle-r 0.3 --robot-r 0.3 --sentinel 100 --ctrl-dt 0.02 --episode-length 3000]`
- **Applicable when:** validating whether ANY two-arm navigation success gain on
  fixed V5 layouts (inference-time filter, retrained policy, reward change) is a
  genuine margin mechanism vs a population window-slide — the "is this champion
  real?" question for a mechanism write-up. Complements
  `knife_edge_margin_flip_contrast.py` (distributional mass/mean-shift test) with
  the paired per-quintile intervention-Δ LOCALIZATION it lacks. Auto-pools seed_*
  subdirs. Created d07-B3 (2026-07-01) to prove the collision-cone champion is a
  real margin-thinning mechanism, not a window-slide.

### `offline_gate_selectivity_sweep_throttle_vs_missteer.py`
- **Description:** Mechanism separator for an INFERENCE-TIME OUTPUT FILTER whose
  selectivity is a single scalar threshold. Exercises the ACTUAL filter callable
  offline over a SWEEP of the threshold and co-reports, per value: FIRING FREQUENCY
  (= duty cycle of any per-step rate-cap → an always-on rate limiter that throttles
  reactive steering), COMMAND DEFLECTION ANGLE raw→filtered (tests the competing
  "mis-steer by rotation" hypothesis — small deflection while firing explodes ⇒
  throttle not rotation), and in-cone/gate-active count. Optionally, from a logged
  eval bundle, reports the raw policy's per-step command-change DEMAND vs the
  filter's decel-cap. Filter callable is pluggable by dotted path (default =
  d07 collision_cone_filter). Synthesizes representative LIDAR fields + raycasts;
  CPU jax, NO GPU, NO re-eval.
- **Usage:** `python autoresearch_round5a/tools/offline_gate_selectivity_sweep_throttle_vs_missteer.py --taus 0.5 1.0 1.5 2.5 --intensity 0.16 --output out.json [--plot out.png] [--filter-path navigation.utils.collision_cone_filter.collision_cone_regulate] [--decel-cap 0.15 --eval-dir <.../seed_x/arm> --density 0.16 --n-fields 3000]`
- **Applicable when:** explaining an INTERIOR optimum or a catastrophe in a swept
  selectivity scalar of an inference-time output filter — separating "fires too
  rarely / under-covers", "just right", and "over-fires / rate-limiter throttle",
  and FALSIFYING a command-rotation ("mis-steer") explanation. Distinct from
  `offline_gate_firing_reconstruction.py` / `deployed_speed_by_inverse_ttc_gate_firing.py`
  (both fixed-threshold): this SWEEPS the threshold and runs the real filter fn.
  Created d07-B3 (2026-07-01): showed the tau=0.5 catastrophe is over-firing of the
  ±0.15 m/s decel-cap (firing 67.5%→14.4%→4.3% over tau 0.5/1.5/2.5), not mis-steer.

### `per_episode_geometric_outcome_classifier.py`
- **Description:** Reconstructs each eval episode's terminal outcome (success / collision /
  timeout) PURELY from trajectory geometry, reading only the standard emitted V5 eval arrays
  (trajectories/commands/goal_positions/obstacle_positions/steps_to_goal .npy). Collision = min
  center-to-center clearance to any obstacle < contact radius (default 0.6 m); success = goal
  reached (< goal_radius, before episode end); else timeout. Gives the per-episode failure LABEL
  the evaluator only reports in AGGREGATE (metrics.json rates; it logs no per-episode class).
  Validated on d10-B4: geometric counts reproduce the evaluator's aggregates essentially EXACTLY
  across all seeds/arms (e.g. rounds_16 seed_1 78/17/5, seed_3 68/28/4). With `--signature` also
  emits per-episode near-contact approach-band behavior (realized closing-speed toward nearest
  obstacle, commanded planar speed, loiter fraction). NOTE: falls are NOT geometrically separable
  from collisions (both are contact) — read fall_rate from metrics.json for that split.
- **Usage:** `python autoresearch_round5a/tools/per_episode_geometric_outcome_classifier.py
  --eval-dir <.../density/intensity_0_16> --output outcomes.json [--signature] [--contact 0.6]
  [--goal-radius 0.5] [--band-lo 0.6 --band-hi 1.5] [--dt 0.02]`
- **Applicable when:** ANY paradigm / ANY density where a mechanism read needs per-episode
  collision/timeout/success labels for outcome-conditioned behavioral analysis (compare the
  near-contact velocity law of collided vs successful episodes, locate which seed lost a behavior,
  split a composite drop into collision-vs-timeout mass). Reads the standard `main.py evaluate`
  bundle. First used on d10-B4 (DAgger correction-depth mechanism).

### `coverage_gap_clearance_closingspeed_histogram.py`
- **Description:** Training-vs-eval density COVERAGE-GAP visualizer in near-contact obstacle-frame
  geometry. For each supplied single-density eval dir, pools near-contact frames and builds a 2D
  histogram over (center-to-center clearance to nearest obstacle, realized closing-speed toward
  it). Comparing a low-density dir (proxy for the training distribution when rollouts are pinned
  there) against a high-density dir exposes whether the low-clearance/high-closing TAIL regime
  that decides collisions is visited during training at all — the coverage-vs-invariance question.
  Reports each dir's tail-regime visitation fraction (default clearance<0.8 & closing>0.22) +
  optional multi-panel png. On d10-B4: tail-regime frac 0.34% @δ0.16 vs 0.18% @δ0.04 (training) —
  the student essentially never trains on the states that decide the hard-density tail.
  DISTINCT from `velocity_field_decomposition_by_distance.py` (goal-frame, bins by distance-TO-GOAL);
  this is obstacle-frame near-contact geometry.
- **Usage:** `python autoresearch_round5a/tools/coverage_gap_clearance_closingspeed_histogram.py
  --eval-dirs '<.../intensity_0_04>,<.../intensity_0_16>' --labels 'd0.04,d0.16'
  --output coverage.json [--plot coverage.png] [--tail-clearance 0.8 --tail-closing 0.22]`
- **Applicable when:** any stream where a hard-density failure might be a state-visitation
  coverage gap rather than a competence gap (DAgger/BC distillation, single-density training,
  narrow-dataset offline RL). Reads the standard V5 eval bundle. First used on d10-B4.

### `matched_decisive_conflict_brake_transition.py`
- **Description:** Matched-entry-state, action-conditioned DECISIVE-CONFLICT transition
  metric compared ACROSS the arms of a sweep. Per episode it pins the decisive near-contact
  conflict (global min-clearance frame), measures the commanded braking (planar cmd-speed drop)
  during the approach window, the local obstacle count, the terminal outcome, and the
  post-conflict commanded speed (hover/stall signature) — all from geometry (no re-eval, no
  checkpoint reload). Then (a) MATCHES conflicts across arms on (closing tier, local-density
  tier) and reports P(succ/coll/tout) + mean commanded-brake per arm at held-fixed geometry —
  this is what separates an INVERTED-U braking-vs-knob signal from a monotone story; (b) reports
  P(outcome | commanded-brake) pooled, the danger-ENDOGENEITY confound-check (more brake →
  worse outcome because braking is TRIGGERED by the worst conflicts, not because it causes them);
  (c) post-conflict hover signature by outcome & arm (over-braking-into-boxed-in-hover vs clean
  thread-through). On d10-B4 (correction-DEPTH sweep, δ0.16, 3 seeds pooled): mean decisive-conflict
  brake r8=0.255 / r16=0.315 / r24=0.255 (inverted-U, peaks middle arm); matched sparse-geometry
  r16 +3pp success; P(succ|brake) .81→.64→.44→.35 (danger-endogenous); r24 timeout post-speed 0.545
  vs 1.39 successes (boxed-in hover). DISTINCT from `sustained_vs_peak_realized_decel.py` (realized
  decel physics), `gate_conditioned_commanded_vs_realized_brake.py` (commanded-vs-realized on a
  firing gate), `clearance_stratified_margin_thinning_vs_window_slide.py` (paired per-quintile margin).
- **Usage:** `python autoresearch_round5a/tools/matched_decisive_conflict_brake_transition.py
  --arms 'r8:<.../eval/seed_*/rounds_8/density/intensity_0_16>' 'r16:<...rounds_16...>' 'r24:<...rounds_24...>'
  --output brake_transition.json [--near-thresh 1.0 --window 40 --local-radius 2.0 --min-cell 12
  --closing-tiers 0.05,0.2 --obst-tiers 3,6 --contact 0.6]` (each `label:glob` expands to per-seed
  single-density `intensity_<d>` dirs; seeds pooled; arm ORDER = the sweep axis).
- **Applicable when:** explaining ANY multi-arm navigation sweep (depth / recipe / architecture /
  reward strength) where a near-contact braking reflex might be the mechanism — the tool that
  distinguishes monotone vs inverted-U in the swept knob AND falsifies a "braking causes the
  outcome" story when braking is really danger-triggered. Reads the standard `main.py evaluate`
  bundle. Promoted from d10-B4 turn-3 (register); smoke-tested reproducing the d10-B4 inverted-U
  braking + danger-endogeneity + hover findings exactly.

### `probe_format_vs_content_erosion_curve.py`
- **Description:** Format-vs-content decodability erosion curve for a safety scalar
  across a run's intermediate training checkpoints. Decodes the SAME target
  (default nearest-obstacle clearance) from the SAME frozen-core embedding with
  BOTH a LINEAR ridge probe (information FORMAT — is it on a straight axis?) AND a
  nonlinear RBF-kernel-ridge probe (information CONTENT — is it there at all?),
  plotting both R^2 curves vs training step. Disambiguates the fundamentally
  ambiguous linear-only erosion signal: a decaying linear R^2 with a FLAT/high
  nonlinear R^2 means the feature was NOT lost — the axis stopped being affine as
  the net warped it into task-shaped geometry (a joint decay of both = genuine
  information loss). This is the mechanism behind the recurring failure mode "a
  linear-probe-gated checkpoint selector ANTI-predicts closed-loop performance" (it
  picks the early under-trained checkpoint of maximal affine redundancy and
  penalizes the finished control representation). Strictly extends
  `probe_erosion_curve_over_training.py` (linear-only) with the content comparator.
- **Usage:** `python autoresearch_round5a/tools/probe_format_vs_content_erosion_curve.py
  --checkpoints-dir <run>/checkpoints --dataset <v5_clean.hdf5>
  --scenarios <scenarios_30x30_v5.pkl> --src-path <worktree>/src
  --output erosion.json [--target nearest_obstacle_dist] [--n-probe 4000]
  [--steps 000000100000,000000600000] [--obstacle-radius 0.3] [--plot erosion.png]`
- **Applicable when:** you are using a probe-R^2-vs-training-step curve to SELECT or
  DIAGNOSE checkpoints (or to read an invariance-auxiliary's effect on a safety
  feature) and need to know whether a decaying probe R^2 means the feature was LOST
  or merely re-encoded into a non-affine geometry. The load-bearing tool for any
  "linear probe anti-predicts navigation" / probe-gated-selector story. Pair with
  `probe_erosion_curve_over_training.py` (linear-only, eval-rollout probe set) and
  `embedding_geometry_recoverability_ab.py` (A/B linear decodability of two matched
  checkpoints). Promoted from d08-B2 turn-2 (register); the linear branch reproduced
  the canonical clearance-probe selection JSON to 4 decimals, and the tool
  demonstrated linear R^2 0.745@100k->0.411@600k while nonlinear stayed ~0.74-0.79
  (info retained, format warped). Smoke-tested: py_compile + --help CLI parse.

### `manifold_distance_invariance_summary.py`
- **Purpose:** Post-processor for `matched_state_gain_vs_manifold_distance.py`.
  Re-scores each arm/partial by the DISTANCE-INVARIANCE of its jacobian gain
  across the near->far manifold-distance bins (coefficient of variation,
  near-minus-far range, OLS slope of gain vs manifold distance, near/far endpoint
  values, and an OOD sign-flip flag) instead of by the overall-mean gain
  MAGNITUDE. Turns an ambiguous "arm A has high gain / arm B has low gain"
  magnitude comparison into the actual generalization discriminator: the winning
  arm's jacobian is FLAT across manifold distance (low CV, slope ~0), while a
  copycat / manifold-parasitic arm's coupling COLLAPSES or INVERTS in the OOD
  tail. EPISTEMIC STATUS: this is a HYPOTHESIS DISCRIMINATOR, not a validated
  selection criterion — distance-invariance-as-the-criterion has NOT yet been
  replicated across seeds or a second OOD axis (kkanbu, d09-B5, 2026-07-02); use
  it to surface invariance-vs-magnitude, do not promote the CV/slope numbers to a
  law off one experiment's six bins.
- **Usage:** `python autoresearch_round5a/tools/manifold_distance_invariance_summary.py
  --gate-dir <.../eval/mechanism_gate/seed_1> --output invariance_summary.json [--glob '*.json']`
  (reads every matched_state_gain JSON in --gate-dir; prints a per-arm/per-partial
  table + writes JSON).
- **Applicable when:** you have a matched-state jacobian (or any per-arm gain)
  binned by manifold distance / OOD radius and need to SCORE OOD GENERALIZATION BY
  INVARIANCE RATHER THAN GAIN MAGNITUDE — i.e., to avoid selecting on a gain that
  merely rides the training manifold. Pairs directly downstream of
  `matched_state_gain_vs_manifold_distance.py`. Promoted from d09-B5 turn-register:
  on the real gate output it flagged OFF's g_recent SIGN-FLIP OOD (+1.22 near ->
  -0.32 far, slope -0.074) while DART's stayed flat (slope -0.001), which inverted
  the card's "high g_recent = healthy damping" premise (high g_recent = the copycat
  self-echo crutch). Smoke-tested on d09-B5 mechanism_gate/seed_1 (exit 0).

### `paired_min_clearance_cdf_intervention_adjudicator.py`
- **Description:** Paired min-clearance-reached CDF adjudicator for a two-arm frozen-policy /
  post-hoc-shield A/B (safety shield, command post-filter, decode tweak) on the standard V5
  evaluate bundle. Answers "does the intervention AVOID the obstacle or merely RESHAPE HOW it
  hits?": reconstructs per-step surface clearance to the nearest obstacle, then compares the
  arms' PAIRED per-episode min-clearance distribution (episodes paired by (seed,index) since a
  fixed-scenario-seed eval makes both arms' scenarios byte-identical) via per-episode diff,
  KS gap vs the n-dependent 0.05 significance floor, and success saved/lost FLIP counts.
  Indistinguishable CDFs + ~0 paired diff => the intervention is on the WRONG (non-avoidance)
  channel (changes how/whether-hard you hit, not WHETHER) and earlier/stronger triggering
  cannot rescue it; an outward shift => genuine spatial-margin avoidance. Optional runway +
  closing-vx on the intervention arm's collision-band episodes. Emits a verdict_hint.
- **Usage:** `python autoresearch_round5a/tools/paired_min_clearance_cdf_intervention_adjudicator.py
  --arm-a-eval '<control root>' --arm-b-eval '<intervention root>' --arm-a-name cap_off
  --arm-b-name gate_0.4 --seeds 1,2,3 --densities 0_12,0_16 --output adj.json` — each `--arm-*-eval`
  root supports a `{seed}` token (e.g. `.../eval/seed_{seed}/gate_0.4`, the seed-above-arm layout)
  OR a plain root with a `seed_<S>/` subdir; then `density/intensity_<DEN>/`.
- **Applicable when:** ANY policy-side / post-hoc intervention A/B on a frozen nav policy (CBF shield,
  speed cap, command deadband/hysteresis, decode filter) where you must decide "does it truly avoid
  vs just reshape the hit." Fills a genuine gap: `failure_closest_approach_by_outcome.py` /
  `closing_speed_vs_gap_pareto_by_outcome.py` slice single-arm by outcome; none does the PAIRED
  min-clearance distribution + save/lost flips. Pair with `realized_impact_speed_at_contact_paired.py`
  for the softens-vs-avoids other half. Promoted from d11-B4 (reanalysis_turn_2.py, kkanbu-directed):
  there both arms' d0.16 min-clr CDFs coincided (paired mean shift +0.005m = 1.7% robot radius,
  KS 0.073 < 0.111) — the clean kill on a forward-speed-cap shield.

### `realized_impact_speed_at_contact_paired.py`
- **Description:** Companion softens-vs-avoids STABILITY-channel probe. For contact episodes
  (min surface clearance < `--contact-m`), computes the realized robot speed carried into the
  closest-approach step (max ||dpos||/dt over a short pre-contact window) for both arms and reports
  the impact-speed distribution + hard-impact tail fractions (frac > cutoffs). If the intervention
  pulls the hard-impact tail DOWN it is a stability-preserving softener; if the impact-speed
  distribution is unchanged, a 0%-fall result is a decel-CLAMP stability-NEUTRALITY guarantee (the
  shield never commands an un-absorbable decel), NOT active softening. Emits a verdict_hint.
- **Usage:** `python autoresearch_round5a/tools/realized_impact_speed_at_contact_paired.py
  --arm-a-eval '<control root>' --arm-b-eval '<intervention root>' --arm-a-name cap_off
  --arm-b-name gate_0.4 --seeds 1,2,3 --densities 0_12,0_16 --output imp.json` (same `{seed}`-token /
  `seed_<S>` root convention as the adjudicator; `--dt` = control timestep, default 0.02s).
- **Applicable when:** after `paired_min_clearance_cdf_intervention_adjudicator.py` shows an
  intervention does NOT avoid — to check whether it at least SOFTENS the contact (stability channel,
  governs collision->fall) or is merely stability-neutral. Promoted from d11-B4 (reanalysis_turn_3.py,
  kkanbu-directed register turn): impact speed was essentially unchanged (d0.16 mean 1.255->1.223 m/s,
  p90 flat) → the 0% fall-rate was a decel-budget-clamp neutrality guarantee, not softening.

### `supervision_target_diagnostics.py`
- **Description:** Two-stage label diagnostic for any imitation/BC stream — answers "is my supervision
  target learnable from the policy input, and is it the RIGHT label?" MODE `oracle` = input-separability
  oracle (free-capacity kNN + Ridge R^2 from the policy's exact input -> target, + kNN label-mixing on
  the positive/large-magnitude samples): low ceiling R^2 + high label-mixing => target aliased / not in
  the input. MODE `swap` = swap-target control (input held fixed; kNN R^2 of the imitation target vs a
  task-derived target + sign-agreement of the expert label with the task-optimal direction): if the task
  target is recoverable while the imitation target isn't, the input is NOT blind — the expert LABEL is
  the wrong/arbitrary one. Diagnostic core (`oracle_diagnostic`, `swap_diagnostic`) is stream-agnostic
  (numpy in); the reference `build_input_and_targets()` is wired for the pil_trajectory nudge-head
  (frozen core plan + 64-beam ring), swap it for another stream's input/target builder.
- **Usage:** `python autoresearch_round5a/tools/supervision_target_diagnostics.py --mode both --dataset <traj.hdf5> --checkpoint <core_best_dir> --output <out.json> --worktree-src <stream_worktree>/src [--nrows 1200000 --nsamp 50000 --gate-threshold 0.5 --lookahead 3 --pos-threshold 0.30]` (`--eval-dir` accepted but unused — this is a training-data/label diagnostic, not an eval-sweep consumer).
- **Applicable when:** diagnosing a FALSIFIED imitation experiment where the policy "senses but commits"
  (e.g. sensed-but-committed=1.0) and you need to separate "coverage/input is blind" from "the
  demonstrator's label is arbitrary w.r.t. the task objective" before choosing a fix (loss-reweight vs
  relabel vs richer input vs inference-time patch). Origin: pil_trajectory-B4 (Focal-R FALSIFIED — proved
  expert-lateral is a partly-arbitrary label: 88% task-target recoverable from the SAME input while the
  expert corrects toward the open side only ~51% of the time). NOTE: heavy boosted-tree oracles (HistGB)
  time out on CPU-oversubscribed nodes — this tool uses kNN + Ridge deliberately; keep OMP threads capped.


### `commitment_representation_signature.py`
- **Description:** Distinguishes DECISIVE TIMING from raw action MAGNITUDE in a policy/head
  A/B, and recovers the circuit-level representational fingerprint behind it. On the
  same-layout paired divergence set (arm-B collides & arm-A succeeds on the identical
  shared-seed scenario) it measures SUSTAINED COMMITMENT over the approach to the closest
  obstacle — fraction of the window committed (|action|>=commit), longest contiguous
  committed run, and ONSET-TO-PEAK LAG (a held hold ~0 vs a late panic spike large) —
  plus the near-obstacle emitted-action DISTRIBUTION over all episodes (hedge-dead-zone /
  committed / at-cap fractions + optional histogram: discrete bimodal-at-cap vs
  mean-hugging continuum). Reconstructs outcome by geometry (collision = closest
  robot-obstacle center-dist < contact) and validates against the reported split. Pure
  numpy on standard V5 main.py-evaluate npy output; physical units via --action-scale.
- **Usage:** `python autoresearch_round5a/tools/commitment_representation_signature.py --eval-dir <exp>/eval --arm-a categorical --arm-b mse --seeds 1,2,3 --density 0_16 --output sig.json [--plot sig.png] [--action-channel 2] [--action-scale 1.2] [--commit 0.4] [--cap 0.70] [--contact-dist 0.62] [--near 2.5] [--window 250]`
- **Applicable when:** any BC/policy A/B whose hypothesis is "arm A is more decisively
  committed" (pil_control head swaps, pil_trajectory waypoint heads, LIDAR-student
  d-streams). Proves the advantage is decisive TIMING (onset-to-peak lag + sustained hold
  + at-cap mode mass) rather than turn-rate authority, and exposes the representational
  reason (argmax bimodal-at-cap vs L2 mean-hugging hedge dead-zone). Origin: pil_control-B3
  (categorical K=21-bin head vs MSE — the round's best imitation win; MSE peaks HARDER yet
  collides, categorical wins capped at +/-0.75). Pairs with `density_robust_commitment_falsifier.py`.

### `density_robust_commitment_falsifier.py`
- **Description:** Tests whether a commitment/decisiveness advantage is a density-invariant
  REPRESENTATIONAL property or a training-density artifact, with a built-in TWO-SIDED
  falsifier so the probe cannot only confirm itself. Per density per arm (seeds pooled):
  at-cap fraction, hedge-dead-zone occupancy, mean |action|, path_efficiency (from
  metrics.json), and on collision episodes the approach-window hedge occupancy +
  onset-to-peak lag. Falsifier read-out: DENSE (causal) — are the losing arm's collisions
  PRECEDED by dead-zone hedging and does that amplify with density? SPARSE (honest cost) —
  does the decisive arm pay a path-efficiency penalty in near-empty rooms (phantom-turning
  / spurious mode-lock) while its at-cap stays non-trivial? If the decisive arm is
  efficient AND decisive everywhere, suspect a density proxy rather than the mechanism.
  Optional 4-panel plot (at-cap, hedge occupancy, path-efficiency, collision-approach hedge).
- **Usage:** `python autoresearch_round5a/tools/density_robust_commitment_falsifier.py --eval-dir <exp>/eval --arm-a categorical --arm-b mse --seeds 1,2,3 --densities 0_01,0_02,0_04,0_08,0_12,0_16 --output ood.json [--plot ood.png] [--action-channel 2] [--action-scale 1.2] [--commit 0.4] [--cap 0.70] [--contact-dist 0.62] [--window 250] [--train-density 0.04]`
- **Applicable when:** you have a commitment/decisiveness A/B (see
  `commitment_representation_signature.py`) and a multi-density eval sweep, and must decide
  whether the advantage is a robust representational property (generalize/promote the
  lesson) or a coverage artifact of the single training density (do not over-claim). The
  sparse-side phantom-turning check is the way to be informatively wrong. Origin:
  pil_control-B3 — categorical's onset-to-peak lag stayed ~0 and at-cap scaled 7%->31%
  across 0.01-0.16 while MSE's hedge occupancy amplified 15%->40% (collisions ~47%
  hedge-preceded); honest sparse cost -0.02 path-eff at 0.01-0.02, flipping positive by 0.08.
---

## Mechanism-analysis: navigation behavioral diagnostics (added 2026-07-02, offline_rl-B3)

Shared loader `_nav_eval_common.py` (helper, not a standalone tool): parses an "arm
density-sweep dir" (`density/intensity_<D>/{commands,trajectories,obstacle_positions,
goal_positions,steps_to_goal}.npy`; sentinel obstacle coord = -1000). `find_arm_dirs`
pools a single arm OR a tree (e.g. `seed_*/beta_*`). Imported by the four tools below;
keep it on `PYTHONPATH` (`tools/` is already added by the analyzer env preamble).

### `speed_vs_obstacle_proximity_profile.py`
- **Description:** Emitted planar speed |(vx,vy)| binned by nearest-obstacle distance,
  conflict-zone freeze fraction, and a non-success FREEZE-vs-WANDER split with mean
  final distance-to-goal, per arm per density. A flat, knob-invariant speed-vs-clutter
  profile => the policy does not modulate speed near obstacles and the swept scalar
  cannot move it (a dead channel).
- **Usage:** `python speed_vs_obstacle_proximity_profile.py --eval-dirs <armA> <armB> ... [--labels ...] [--densities 0.16 0.12] [--conflict 1.2] [--freeze-speed 0.10] [--output out.json]`
- **Applicable when:** attributing a velocity policy's high-density collapse to the speed
  channel; testing freeze-at-geometry vs wander-in-open. Any velocity-output stream.

### `goal_heading_alignment_vs_geometry_profile.py`
- **Description:** Goal-heading alignment cos(realized motion dir, direction-to-goal)
  binned by (a) nearest-obstacle distance and (b) distance-to-goal, per arm; plus
  vx/|vy|/|vyaw| composition (conflict vs open), contact fraction, and success-vs-failure
  alignment. Distinguishes a clutter-avoidance cap from a goal-representation-RANGE cap;
  a flat & knob-invariant profile is a representational cap the scalar cannot move.
- **Usage:** `python goal_heading_alignment_vs_geometry_profile.py --eval-dirs <armA> <armB> ... [--labels ...] [--densities 0.16] [--output out.json]`
- **Applicable when:** localizing a nav failure in the directional channel and testing
  whether a single-axis sweep moves it. Any velocity-output stream.

### `success_frontier_vs_initial_distance.py`
- **Description:** Success rate binned by INITIAL distance-to-goal, per arm per density.
  A knob-invariant curve proves a swept scalar slides the operating point along a FIXED
  success frontier (success gated by start distance) rather than adding competence.
- **Usage:** `python success_frontier_vs_initial_distance.py --eval-dirs <armA> <armB> ... [--labels ...] [--densities 0.16 0.12] [--goal-radius 0.6] [--output out.json]`
- **Applicable when:** a single-axis sweep comes back flat/structureless and you need to
  prove the flatness is a fixed frontier, not aggregate noise. Any velocity-output stream.

### `demo_vs_policy_alignment_fork.py`  ← the high-value universal
- **Description:** THE FORK TEST — when an imitation/offline policy fails far from goal,
  is the ceiling in the DATA or the LEARNER? Computes the DEMONSTRATION dataset's own
  goal-heading alignment vs distance-to-goal (from obs goal-bearing + first waypoint) and
  overlays the learned policy's alignment. Demo-high + policy-collapse (gap widening with
  distance) => learning/value-representation gap (recoverable, fix method/target); demo
  also decaying => data-coverage/target-ambiguity cap (fix dataset). Obs layout is flag-
  configurable (V5 defaults: dist col 0, bearing col 1 * pi, reference_distance 30√2).
- **Usage:** `python demo_vs_policy_alignment_fork.py --demo-hdf5 <demos.hdf5> [--eval-dirs <policy_arm> ...] [--policy-density 0.16] [--reference-distance 42.426] [--goal-dist-col 0] [--goal-bearing-col 1] [--bearing-scale 3.14159] [--subsample 20] [--output out.json]`
- **Applicable when:** attributing a far-range/OOD failure of ANY imitation or offline-RL
  stream (pil_control, pil_trajectory, offline_rl, d06-d11) to dataset coverage vs the
  learner — the cheapest reliable route to knowing whether to fix data or method.
  (Validated on offline_rl-B3: demo 0.96→0.75 vs policy 0.94→0.33 with distance = learner gap.)
