# summary_so_far — Stream `pil_trajectory`, Batch 2

## Current state relevant to this stream

**Anchor / bar.** Own-stream anchor `state/anchors/pil_trajectory.json`:
`composite_weighted` = **63.39** (single-seed 2024, obs_dim 66, non-provisional, human-seeded B0). Per-density success: 0.01:98 | 0.02:94 | 0.04:77 | 0.08:62 | 0.12:48 | 0.16:45. This is the round's LOWEST anchor; the velocity sibling `pil_control` anchors ~78.72 on the SAME demos -> an intrinsic ~15.33 pp "trajectory-mode handicap" is baked into the 63.39 itself (program.md §12.5, §13.6). Anchor CI is degenerate (single seed); any 3-seed claim within seed noise of 63.39 is not a real improvement.

**Batch-1 result (COMPLETE, FALSIFIED).** `experiment_cards/pil_trajectory/batch_1/B1.json`: B1 wrapped an ACT-style **multimodal CVAE** waypoint head around the immutable core MLP to break MSE mode-averaging. 3-seed composite **53.54 +/- 0.56** -> **-9.85 vs anchor, ROBUSTLY FALSIFIED** (CI upper 54.17 still 9.2 pp below anchor); monotonically worst at the up-weighted high densities (0.12:-14.3, 0.16:-17.0).

**Decisive mechanism (B1 parts 6-7).** The CVAE did NOT collapse (KL 3.73 nats, 4/8 dims active; loads near obstacles). At z=0 it emits **expert-curvature waypoints** (terminal |y|=1.19 m vs GT 1.17; curvature 0.384 vs GT 0.379). The -9.85 decomposes into (1) a capacity/regularization tax (z=0 decoder fits expert waypoints **76% worse**, val MSE 0.065->0.115) giving ~-3 pp at ALL densities, and (2) z=0 mode-averaging in only ~12% genuinely-bimodal states giving the high-density-specific loss. But BOTH ride on the DOMINANT, density-blind bottleneck: the **PURE-PURSUIT TRACKER discards the evasive content** -- measured eval commands show **mean|vy| = 0.000** (lateral channel structurally unused), **|vyaw| only ~17% of the 0.75 rad/s ceiling** even at d=0.16, vx flat ~1.08, path efficiency ~1.02 (near-straight). Conclusion verbatim: **"the CVAE was the right fix for the WRONG bottleneck."** Part-7 redirect: **target the TRACKER, not the head.** Drop the CVAE.

## Codebase finding -- the pivotal §5 question (RESOLVED by inspection)

**Question:** is the pure-pursuit waypoint->velocity tracker (a) a replaceable/config-driven module, or (b) part of the frozen eval pipeline?

**Answer (from code): (a)-leaning HYBRID -- tracker PARAMETERS are unambiguously tunable; the conversion FUNCTION sits in the checkpoint-load path that B1 already extended; only the density-sweep rollout + composite scoring are frozen.**

- The conversion `trajectory_to_velocity` (pure pursuit) lives in `src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py`, invoked inside the loaded policy's `apply_fn` closure in `src/navigation/utils/load_checkpoint.py` (L472-525). The network emits 20D waypoints; pure-pursuit converts -> [vx, vy, vyaw].
- ALL tracker params are read from the **mutable** `trajectory_config` in the eval config (`.../Go1NavigationForestEnvV5/pil_trajectory/evaluation_config.py`): `lookahead_index=5`, `min_alignment_factor`(MAF)`=0.0`, `max_speed=0.75`, `max_yaw_rate=0.75`, `goal_threshold=0.5`, and a `use_lidar_safety` switch (selects `safe_trajectory_to_velocity`). The config comment AND program.md §5 ("Control-side parameters -- MAF, Pure-Pursuit `lookahead_index`, trajectory horizon") AND §12.5 explicitly declare these **kkanbu-tunable**. So tuning the tracker is unambiguously §5-legal.
- **Structural fact:** pure-pursuit is a NON-HOLONOMIC (unicycle) controller -- `trajectory_to_velocity_wrapper.py` L223 `safe_vy = base_velocity[1]  # Always 0 from pure pursuit`. So vy=0 is hard-wired by the controller geometry: **parameter tuning alone can NEVER produce lateral evasion**; only a different (holonomic / learned) tracker can. The env DOES accept lateral commands (`command_config.max_velocity=[1.5, 0.8, 1.2]` -> vy max 0.8 m/s), so the locomotion layer can execute vy -- the bottleneck is purely the conversion. Yaw evasion, by contrast, IS reachable by tuning (lower lookahead_index -> chase a nearer waypoint -> sharper turns; raise max_yaw_rate).
- Replacing pure-pursuit with a richer/learned tracker would live in `load_checkpoint.py`'s apply_fn (the SAME file B1 extended with a `cvae_trajectory` network-rebuild branch under code-review approval), NOT in the frozen `evaluator.py::evaluate()` rollout/scoring. So a learned tracker is a **boundary judgment call** for the brainstormer/code-reviewer, but precedent (B1) supports network-side extensions there.

## Relevant prior websearch (batch_1)
`websearches/pil_trajectory/batch_1/report.md` already surfaced tracker-tuning leads: "Dynamic Lookahead PP via RL" (arxiv 2603.28625), "Learning to Tune Pure Pursuit" (arxiv 2602.18386), waypoint-based IL (AWE, arxiv 2307.14326). Batch-1 prioritized the (now-falsified) distributional head; the tracker leads were the under-explored thread that batch-2 must now pursue.

## Known open questions for batch-2 search
1. **Holonomic / lateral-preserving trackers**: what waypoint->velocity controllers retain lateral (vy) motion that geometric pure-pursuit zeroes? (holonomic pure-pursuit, vector-field / potential-field tracking, MPC trackers, learned trajectory-conditioned velocity heads.)
2. **Lookahead / MAF tuning effects**: how does shrinking lookahead distance trade cornering aggressiveness vs oscillation/stability in cluttered tracking -- to set the cheap param-sweep priors.
3. **Learned/differentiable trackers**: end-to-end waypoint-conditioned velocity policies that preserve back-loaded curvature & lateral evasion, trainable offline from the SAME demos (no re-collection) around the immutable core.
4. **If tracker were eval-fixed (it is not, but bound the fallback)**: §5-legal head-side levers that make the EXISTING pure-pursuit track more evasively (denser/closer-spaced waypoints front-loading the curvature pure-pursuit's lookahead actually reads).
