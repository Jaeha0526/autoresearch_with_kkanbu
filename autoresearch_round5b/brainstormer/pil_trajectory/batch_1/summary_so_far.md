# Summary So Far — Brainstormer, Stream `pil_trajectory`, Batch 1

## 1. This stream-batch's websearch findings
(source: `autoresearch_round5b/websearches/pil_trajectory/batch_1/report.md`)
- **Premise reframed**: the B0 anchor is NOT ~0% at high density. Per-density
  98|94|77|62|48|45 across δ=0.01..0.16 — a monotone but non-catastrophic falloff
  (45% at the hardest density). §12.5's "trajectory ~0% at high density" was
  V3-era; trajectory BC is viable here. The real lever is **OOD-density
  generalization** (the up-weighted 0.08/0.12/0.16 densities, weights 1.5/2.0/2.5).
- **Mechanism hypothesis (highest-leverage)**: residual high-density collisions are
  consistent with **MSE mode-averaging** under left/right perceptual symmetry —
  unimodal-MSE regression averages two valid avoidance paths into a near-straight
  waypoint trajectory, which pure-pursuit then chases into the obstacle. Fix:
  replace/augment the unimodal-MSE waypoint head with a **distributional /
  multimodal head** (CVAE à la ACT [arxiv 2304.13705], BeT tokens, or diffusion)
  built *around* the immutable core MLP. Legitimate for a paradigm stream (new
  loss/arch allowed by §5 for paradigm streams; only d10/d11 are negation-tuning).
- **Cheaper alternatives flagged**: pure-pursuit `lookahead_index` sweep (cheapest
  composite mover, no retrain — but degenerate as a 1+2 retrained "experiment");
  horizon sweep (needs trajectory-dataset re-derivation; shorter may aid OOD
  reactivity but the report warns "longer is not necessarily better" — longer
  reduces compounding error yet degrades up-weighted dense densities).
- **Covariate-shift attack (in-paradigm)**: DAgger (privileged full-map expert
  relabels student-visited states) or DART (noise-injected demos) targets the
  98→45 falloff; DAgger more aligned but costlier, DART one-shot.

## 2. Project conventions for this stream (verbatim — program.md §12.5 / §5)
- "Action space: 10 waypoints `[x1, y1, ..., x10, y10]`, `trajectory_scale = 5.0`
  (meters). ... The training/eval invariant is pinned at 5.0."
- "`lookahead_index`: which waypoint Pure Pursuit chases (tunable)"
- "Network: `TrajectoryPolicyNetwork` (75D → core MLP → 20-dim waypoint output)"
- "Demo dataset: `data/imitation/forest/v5_clean_trajectory.hdf5`"
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 —
  default **k=1**. Datasets for any k ≤ 3 are sliced from the canonical k=3 / 75D
  bundle (no re-collection)."
- "Known issue (carried into R5): trajectory-mode currently underperforms
  velocity-mode ... designed with this finding as the context, not a presumed
  property."
- §5 immutable core: "Network hidden sizes for the core policy MLP: `(512, 256,
  128)`. Non-negotiable. Auxiliary modules around the core MLP may have their own
  dimensionalities — those are free."

## 3. Within-stream prior cards (R5)
- **pil_trajectory-B0** (batch 0, `complete`, human-seeded anchor): BC trajectory,
  `policy_type="trajectory"`, horizon 10, `trajectory_scale=5.0` pinned, core MLP
  [512,256,128] + LIDAR attention, **action_history_len=0 → 66D obs**, lr 1e-3
  CONSTANT, batch 1024, seed 42, early-stopped ~118.5k (best 108.5k), dataset
  `v3_clean_trajectory_v2.hdf5` (== `v5_clean_trajectory_v2.hdf5[:, :66]`).
  Card NOTE: "run batch-1 at k=0 too so the obs-dim change isn't a silent confound
  on every comparison." `recipe` block present and non-empty (HARD STOP cleared).
  Result composite 71.8 single-seed at card time; **reconciled anchor =
  `state/anchors/pil_trajectory.json` composite_weighted 63.39** (single_seed=True,
  **provisional=False**, obs_dim=66, all 6 densities present, seed 2024).
  Per-density anchor: 0.01:98 | 0.02:94 | 0.04:77 | 0.08:62 | 0.12:48 | 0.16:45.
- The anchor is **non-provisional** → numerically usable as the batch-1 bar.

## 4. Cross-stream R5 cards relevant to this stream
- none. (`grep -rl pil_trajectory experiment_cards/` outside this stream's own dir
  returned nothing; batch-1 designs blind to siblings per §12.6/ADR 0012.)

## 5. Reopen candidates in this stream
- none. (Only `batch_0` exists; no prior batch-1 cards with `reopen_candidate`.)

## 6. What is UNKNOWN
- **Is the high-density falloff (62→48→45 at δ=0.08/0.12/0.16) driven by MSE
  mode-averaging, or by something else (capacity, compounding pure-pursuit error,
  insufficient demo coverage at high density)?** This is the central question. A
  multimodal head is the cleanest probe: if mode-averaging is the cause, breaking
  the unimodal bottleneck should lift exactly the up-weighted densities; if it is
  not, the composite will not move and the hypothesis is falsified.
- **Does keeping k=0 (memoryless) leave a symmetry-breaking gap that a multimodal
  head can fill spatially, independent of temporal action history?** B0/anchor are
  k=0; the websearch and B0 NOTE both insist batch-1 stay k=0 to keep the
  comparison confound-free. So the experiment must isolate the head change.
- **How much OOD-density headroom exists at all from a pure BC recipe** before a
  covariate-shift attack (DAgger/DART) becomes necessary? Batch-1 answers the
  cheaper architectural question first; DAgger/DART are reserved for later batches.
