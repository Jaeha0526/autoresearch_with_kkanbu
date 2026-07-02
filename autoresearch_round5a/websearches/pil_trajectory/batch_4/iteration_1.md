# Iteration 1 — Stream `pil_trajectory`, Batch 4

## kkanbu's request
(session a776d806-c29b-41d7-b958-72d8352fa64c, turn 1, learn=False — did NOT return ENOUGH)

> The mechanism story here is clean and I trust it: the gate's coverage is fine, the head under-fires,
> and the most plausible cause is a zero-dominated regression target — that's exactly the kind of
> diagnosis where I want prior art before committing the one axis. Run these three:
> (1) "imbalanced regression rare label reweighting deep imitation learning" — to pin down the
> focal-for-regression / inverse-frequency / density-weighted MSE family for continuous targets where
> most labels sit at zero;
> (2) "DAgger near-collision corrective supervision navigation behavioral cloning" — for the
> conflict-state-concentrated supervision angle, since your gated-conflict subset is essentially a
> pre-identified hard-example set;
> (3) "multi-step lookahead obstacle avoidance vs single offset waypoint correction" — to scope the
> single-δ myopia fallback, since 10%→25% displacing into a neighbor is a real second-order failure
> that scales with density.
> I'd run the imbalanced-regression term first; it's the load-bearing one. One caution: keep this a
> single axis with everything else frozen, because the whole value of this slot is attribution — if you
> reweight AND change to multi-δ at once you can't tell which fixed the head. The myopia fix should be a
> separate batch unless the field tells you the two are inseparable.

(graph confidence 0.622; llm_confidence 0.70; flagged=false. kkanbu noted the imbalanced-regression and
DAgger-corrective literatures are NOT in its graph — the term recommendations are extrapolated from its
methodological values, so the literature grounding is exactly what this websearch supplies.)

## Search terms used
1. "imbalanced regression rare label reweighting deep imitation learning zero-dominated continuous target"
2. "DAgger near-collision corrective supervision navigation behavioral cloning"
3. "multi-step lookahead obstacle avoidance vs single offset waypoint correction myopia"

## Findings

### Term 1: imbalanced regression / rare-label reweighting (THE load-bearing term)
- [Yang et al. ICML 2021] "Delving into Deep Imbalanced Regression (DIR)" — defines DIR (continuous
  targets, most observations at a dominant value, must generalize to the rare tail) and introduces the
  two canonical fixes: **LDS (Label Distribution Smoothing)** — convolve the empirical label histogram
  with a symmetric kernel to get an *effective* label density, then **up-weight rare targets by the
  inverse of that smoothed density** — and **FDS (Feature Distribution Smoothing)** — calibrate the
  feature statistics across neighboring target bins so the rare-target features aren't collapsed. Also
  references **Focal-R**: a focal-style loss for regression where the per-sample weight scales with the
  prediction error (large-error/rare samples kept near weight 1, easy small-error samples down-weighted).
  URL: https://arxiv.org/abs/2102.09554 ; project: https://dir.csail.mit.edu/
- [Springer AI Review 2026] "Deconstructing deep imbalanced regression: a comprehensive review" —
  taxonomizes DIR methods into **four families: (1) loss re-weighting** (inverse-frequency /
  density-based weighting, DenseLoss, Focal-R), **(2) distribution resampling**, **(3) label-space
  smoothing** (LDS), **(4) representation-space calibration** (FDS). URL:
  https://link.springer.com/article/10.1007/s10462-026-11570-1 (auth redirect; taxonomy from search abstract)
- [Steininger et al.] "DenseLoss" — density-based reweighting of the regression loss by kernel-smoothed
  label density (cited within the DIR literature). Mentioned in search summary alongside LDS.
- Interpretation: this is a DIRECT, named match to our zero-dominated corrective-δ problem. The simplest
  single-axis B4 lever = **inverse-effective-density (LDS-style) reweighting of the head's regression
  loss**, or equivalently up-weight the gated-conflict (non-zero-δ) frames relative to the open-space
  δ≈0 majority. Focal-R is the closest "focal loss for regression" if a magnitude-driven reweight is
  preferred over a frequency-driven one.

### Term 2: DAgger / conflict-concentrated corrective supervision
- [Kelly et al. 2019] "HG-DAgger: Interactive Imitation Learning with Human Experts" — learns an
  **uncertainty-based safety threshold that GATES when corrective supervision is collected**, concentrating
  expert effort on failure-prone (near-collision) states rather than uniformly. Directly analogous to
  our pre-identified gated-conflict subset: the gate already flags the hard states; the open question is
  weighting their supervision, not detecting them. URL: https://arxiv.org/abs/1810.02890
- [survey hits] vanilla DAgger checks for unsafe/near-collision states and aggregates more data there so
  the policy learns to handle them; Intervention-Aided RL (arXiv 1811.06187) hands control to the expert
  exactly in likely-failure states. URL: https://arxiv.org/abs/1811.06187
- Interpretation: the field's standard answer to "rare safety-critical states get drowned" is to
  CONCENTRATE supervision on them (DAgger aggregation, intervention gating). We already HAVE the
  conflict subset identified by the gate — so the cheapest realization is a static reweight/oversample
  of that subset in the existing offline BC loss (no online expert needed), with DAgger-style
  conflict-concentration as the conceptual justification.

### Term 3: multi-step vs single-offset correction (myopia FALLBACK)
- [2025] "Future-Oriented Navigation: Dynamic Obstacle Avoidance with One-Shot Energy-Based Multimodal
  Motion Prediction" — generates **high-resolution multi-step predictions in a single operation** and
  **groups nearby obstacles** so the planner accounts for multiple obstacles simultaneously, explicitly
  mitigating the "avoid one obstacle, hit the neighbor" single-maneuver failure. URL:
  https://arxiv.org/abs/2505.00237
- [arXiv 2306.08776] "Online Learning for Obstacle Avoidance"; [PMC10675226] driving-safety-field
  dynamic path planning — both note single-step cost functions lack multi-time-step lookahead foresight;
  added lookahead improves planning. (supporting, generic)
- Interpretation: confirms the myopia fallback is a real, recognized failure class and that the field's
  fix is multi-step / multi-waypoint corrective output + neighbor-grouping — but this is a SECOND axis.
  Per kkanbu's caution, keep it for a separate batch unless the supervision-rebalance saturates.

## Interpretation (this turn)
The load-bearing term landed a direct named match: Deep Imbalanced Regression (LDS/FDS/Focal-R/DenseLoss)
is exactly the toolkit for a zero-dominated continuous corrective target, and DAgger-family work supplies
the "concentrate supervision on the gated near-collision subset" justification. Both point at the SAME
single-axis B4 lever — reweight/rebalance the corrective-δ loss toward the rare non-zero gated-conflict
frames — with two concrete instantiations (inverse-effective-density LDS-style weighting vs Focal-R
error-driven weighting). The myopia multi-step fix is corroborated but is a distinct second axis.
