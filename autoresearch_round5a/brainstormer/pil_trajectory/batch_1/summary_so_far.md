# Summary So Far — Brainstormer, Stream `pil_trajectory`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/pil_trajectory/batch_1/report.md` (kkanbu returned `ENOUGH` on turn 1; 3 grounding WebSearches run for citations).
- **kkanbu pre-committed to a lever without needing a search**: cheapest high-value move is `action_history_len` k>0 (start k=1, maybe k=2), targeting the dominant weighted tiers (δ 0.08/0.12/0.16) where the 63.39 composite actually lives. Published work (arXiv 2506.16623) independently confirms action history as the cure for memoryless decision-oscillation. (`websearches/.../iteration_1.md`, Term 1)
- **Confound caveat (from B0 card, not kkanbu):** the batch-0 anchor is k=0/66D; the B0 card explicitly asks batch-1 to *also* run at k=0 so the obs-dim change isn't a silent confound. Tension to reconcile to ONE clean single-axis mutation. (`websearches/.../report.md` "For the brainstormer")
- **Second lever — `lookahead_index` sweep**: lookahead is pure pursuit's one "very sensitive" smoothness-vs-reactivity knob (Nav2 regulated-PP docs; ICAR 2021 adaptive-lookahead). R5 known confound: trajectory EVAL uses `lookahead_index=5` while training config used 1 — keep train/eval consistent and attributable. (Term 2)
- **Deeper anomaly to keep live:** why trajectory mode underperforms velocity at high density. Sphinx (arXiv 2412.05426): pure sparse-waypoint actions trade away per-timestep reactivity dense clutter needs. If action-history alone does NOT recover the dense tiers, that resistance is the real signal. (Term 3)

## 2. Project conventions for this stream (program.md §12.5, verbatim anchors)
- "Action space: 10 waypoints `[x1, y1, ..., x10, y10]`, `trajectory_scale = 5.0` (meters). ... The training/eval invariant is pinned at 5.0 (`src/navigation/configs/pil_forest_trajectory_config.py`)."
- "Pure-pursuit conversion: waypoints → 3D velocity command at runtime — `lookahead_index`: which waypoint Pure Pursuit chases (kkanbu-tunable)"
- "Network: `TrajectoryPolicyNetwork` (75D → core MLP → 20-dim waypoint output) in `src/navigation/networks/student_policy_network.py`"
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 — default **k=1**. Datasets for any k ≤ 3 are **sliced from the canonical k=3 / 75D bundle (no re-collection)**; `TrajectoryPolicyNetwork`'s input layer auto-adapts. ... the batch-0 anchor may differ in obs dim from later experiments."
- "**Known issue (carried into R5)**: trajectory-mode currently underperforms velocity-mode (~0% success rate at high densities) despite the theoretical advantages of waypoint actions. This is one of the open questions Round 5 is structured to make progress on — `pil_trajectory` slots should be designed with this finding as the context, not a presumed property."
- §13.6 (MAF/oscillation case study): the principled fix for memoryless decision-flipping is appending action history (V3 66D → V5 75D); H1 ablation found `k=1` (single most-recent action) recovers the smoothing at the best success/smoothness tradeoff → R5 defaults k=1; 3-step is the fallback if PPO jerkiness returns.

## 3. Within-stream prior cards (R5)
- **pil_trajectory-B0** (`experiment_cards/pil_trajectory/batch_0/B0.json`), category "BC trajectory (V3 obs)", status `complete`, `reopen_candidate=false`.
  - Recipe: `algorithm=bc_trajectory`, `env=Go1NavigationForestEnvV5`, `action_history_len=0` → 66D obs, `policy_type="trajectory"`, `trajectory_horizon=10`, `output_dimension=20`, `trajectory_scale=5.0`, core MLP `[512,256,128]` + LIDAR attention. `rl_config`: lr `1e-3` **constant**, batch 1024, seed 42, warmup 0, min_lr_ratio 0.01, patience 20, early-stopping on, no lidar_augment, no aux proximity. Dataset `data/imitation/forest/v3_clean_trajectory_v2.hdf5` (== v5_clean_trajectory_v2.hdf5[:, :66]; slice via `tools/slice_obs_to_v3.py`). `restore_checkpoint_path=null` (trained from scratch). Early-stopped ~118.5k (best 108.5k).
  - **Anchor** (`state/anchors/pil_trajectory.json`): composite_weighted **63.39**, `single_seed=true`, `provisional=false` (all 6 densities present), `obs_dim=66`, seed 2024. Per-density success: 0.01:98 | 0.02:94 | 0.04:77 | 0.08:62 | 0.12:48 | 0.16:45. (Note: B0 card `5_actual_result` cites an older 71.8 from a different seed; the **current usable numeric bar is the re-anchored 63.39**.)
  - B0 card NOTE verbatim: "anchor is k=0; run batch-1 at k=0 too so the obs-dim change isn't a silent confound on every comparison." → tension with kkanbu's k>0 instinct (reconcile to one clean mutation).

## 4. Cross-stream R5 cards relevant to this stream
None surfaced. This is a paradigm stream at batch-1 (t=0); per §4.2 paradigm batch-1 designs from paradigm priors, not sibling numbers. No other stream's part-7 directly attacks a pil_trajectory constraint at this time.

## 5. Reopen candidates in this stream
None. B0 is the only prior card and has `reopen_candidate=false`.

## 6. What is UNKNOWN (the questions kkanbu's proposal should address)
- **Does action history recover the dense tiers for trajectory mode?** The 63.39 composite is dominated by the weighted δ 0.08/0.12/0.16 tiers (weights 1.5/2.0/2.5) where B0 sits at 62/48/45. §13.6 says k-history is the principled fix for memoryless oscillation, but B0 is k=0 — is the trajectory head's clutter weakness a *memorylessness* problem (curable by k=1) or a *waypoint-action reactivity* problem (Sphinx anomaly, NOT curable by history)?
- **k=0-vs-k=1 confound reconciliation.** §4.5 requires batch-1 to be a single-axis modification of the B0 recipe scored against the 63.39 anchor. The B0 card asks for a matched k=0 control. How does kkanbu want ONE clean mutation framed — k=0→k=1 *is* the single axis (anchor already supplies the k=0 control), or some other single axis?
- **Which single lever?** action_history_len (k=0→1), `lookahead_index` (train/eval consistency at 5 vs 1), or an optimization-only add (B0 lr is constant → cosine+warmup). Per §4.5 / §5, exactly one attributable axis relative to the *actual* B0 recipe.
- **Expected magnitude + falsification.** Which density tiers should move, by how much vs 63.39, and the one-sentence FALSIFIED clause guarding against category-error retirement.
