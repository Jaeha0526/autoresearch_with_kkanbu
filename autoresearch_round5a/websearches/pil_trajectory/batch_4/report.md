# Websearch Report — Stream `pil_trajectory`, Batch 4

**Stream**: pil_trajectory
**Batch**: 4
**Total iterations**: 2 (kkanbu returned ENOUGH on turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 4 (1 thin arxiv abstract, 1 auth redirect not followed — taxonomy from search summary, 2 usable)
**Cap hit**: no (well under the 5-iteration cap)
**kkanbu unreachable events**: 0
**kkanbu session**: a776d806-c29b-41d7-b958-72d8352fa64c (reused both turns; learn=False both calls; profile=scientist)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 terms; did NOT return ENOUGH — wanted literature grounding before committing the single axis, noting the imbalanced-regression + DAgger-corrective literatures are NOT in its graph):
- "imbalanced regression rare label reweighting deep imitation learning"
- "DAgger near-collision corrective supervision navigation behavioral cloning"
- "multi-step lookahead obstacle avoidance vs single offset waypoint correction"

**Search resolution**:
- Term 1 (load-bearing — zero-dominated regression target) → [see iteration_1.md](iteration_1.md)
  - Key finding: Deep Imbalanced Regression is a named, direct match. LDS (inverse effective-density
    reweighting), FDS (feature smoothing), and Focal-R (focal loss for regression, error-driven
    per-sample weight) are the canonical toolkit for continuous targets dominated by one value with a
    rare tail that gets under-predicted. [cite: arXiv 2102.09554; Springer 10.1007/s10462-026-11570-1]
- Term 2 (conflict-concentrated corrective supervision) → [see iteration_1.md](iteration_1.md)
  - Key finding: HG-DAgger gates corrective supervision by an uncertainty/safety threshold onto
    near-collision states; we already HAVE the gated-conflict subset, so a static reweight/oversample of
    it in the existing offline BC loss realizes the same "concentrate supervision on the hard tail" idea
    with no online expert loop. [cite: arXiv 1810.02890; arXiv 1811.06187]
- Term 3 (myopia fallback — single-δ vs multi-step) → [see iteration_1.md](iteration_1.md)
  - Key finding: multi-step / multi-waypoint prediction + neighbor-grouping is the field's fix for
    "avoid one, hit the neighbor" — confirms the fallback is real but is a DISTINCT second axis.
    [cite: arXiv 2505.00237]

### Turn 2 — ENOUGH
**kkanbu's decision**: returned ENOUGH (convergence of two independent literatures on the same
single-axis lever; a third term would be neat-filing). Committed B4 to:
- **Focal-R (error-driven focal-loss-for-regression) reweighting of the corrective-δ head loss**,
  preferred OVER LDS-style static inverse-density reweighting, because the error-driven weight
  self-targets the rare conflict frames the head currently gets wrong (the under-fired residuals) and
  backs off already-winnable frames — cheapest to attribute, avoids the blunt-global-penalty trap.
- **Focal-R focusing parameter = the single swept scalar** (no literature constant; pilot it).
- Everything else FROZEN: matched B0 recipe, gate fixed, lookahead=3 train+eval-consistent, single
  bounded δ.
- **Two-sided falsifier**: gated-conflict tail clearance delta must rise above ~0 AND dense-tier success
  lift further, WITHOUT regressing the δ≈0 mass / low-density bands / the existing d0.12 gain.
- No new search terms (loop closed). [see iteration_2.md](iteration_2.md)

## Citations summary
- [Yang et al., ICML 2021] "Delving into Deep Imbalanced Regression" — https://arxiv.org/abs/2102.09554
  (project https://dir.csail.mit.edu/) — used in: iteration_1 Term 1 (LDS / FDS / Focal-R — the canonical
  zero-dominated continuous-target reweighting toolkit; the direct named match to the B4 problem).
- [Springer AI Review 2026] "Deconstructing deep imbalanced regression: a comprehensive review and
  experimental evaluation" — https://link.springer.com/article/10.1007/s10462-026-11570-1 — used in:
  iteration_1 Term 1 (four-family DIR taxonomy: loss re-weighting / distribution resampling / label-space
  smoothing / representation calibration). Auth redirect; taxonomy from search abstract, not full text.
- [Steininger et al.] "DenseLoss" (density-based regression-loss reweighting) — referenced within DIR
  literature; used in: iteration_1 Term 1 (the density-weighted-MSE family).
- [Kelly et al. 2019] "HG-DAgger: Interactive Imitation Learning with Human Experts" —
  https://arxiv.org/abs/1810.02890 — used in: iteration_1 Term 2 (uncertainty-gated corrective
  supervision concentrated on near-collision states; conceptual justification for reweighting the
  already-gated conflict subset).
- [Intervention-Aided RL] "Intervention Aided Reinforcement Learning for Safe and Practical Policy
  Optimization in Navigation" — https://arxiv.org/abs/1811.06187 — used in: iteration_1 Term 2
  (expert takes control in likely-failure states — conflict-concentrated supervision).
- [2025] "Future-Oriented Navigation: Dynamic Obstacle Avoidance with One-Shot Energy-Based Multimodal
  Motion Prediction" — https://arxiv.org/abs/2505.00237 — used in: iteration_1 Term 3 (multi-step
  multi-waypoint prediction + neighbor-grouping mitigates the avoid-one-hit-neighbor single-maneuver
  failure; the myopia fallback's field precedent).
- [2023] "Online Learning for Obstacle Avoidance" — https://arxiv.org/abs/2306.08776 — used in:
  iteration_1 Term 3 (supporting: single-step cost functions lack multi-step lookahead foresight).

## Dead ends
- WebFetch of the DIR arXiv abstract (2102.09554) returned only a thin abstract (no LDS/FDS/Focal-R
  formulae); the mechanistic detail came from the WebSearch summary instead. No fabrication — LDS/FDS/
  Focal-R are confirmed by name in the search result text + the Springer taxonomy.
- WebFetch of the Springer review hit a 303 auth redirect (idp.springer.com); not followed (paywalled).
  The four-family taxonomy was taken from the WebSearch abstract, not the full text.
- Term 3 is a confirmed but DISTINCT second axis (myopia fallback); kkanbu explicitly kept it OUT of the
  single-axis B4 design unless the supervision-rebalance saturates — so it is documented, not a B4 lever.

## For the brainstormer
- **Committed single-axis B4 lever (kkanbu ENOUGH)**: reweight the corrective-δ regression loss of the
  EXISTING B3 nudge head toward the rare non-zero gated-conflict frames, using **Focal-R** (focal loss
  adapted to regression: per-sample weight scales with prediction error, e.g. w ∝ |error|^γ, so the head
  spends capacity on the conflict frames it currently under-fires and backs off the easy δ≈0 mass).
  kkanbu preferred Focal-R OVER LDS-style static inverse-effective-density reweighting precisely for
  attribution: the static-density weight up-weights all rare frames uniformly (including already-winnable
  ones), blurring what moved; the error-driven weight self-targets the under-fired residuals.
- **The single swept scalar = the Focal-R focusing parameter γ** (no literature constant — pilot it).
  Hold EVERYTHING else frozen: matched B0 recipe, the gate (fixed danger window), bounded single δ,
  lookahead=3 train+eval-consistent, frozen BC core MLP (512,256,128). This is the §12.8 auxiliary-head
  pattern continued — supervision change only, no new architecture/paradigm/loss-family.
- **Two-sided falsifier (write it numerically)**: H falsified UNLESS (i) the residual clearance delta on
  the gated-but-zero conflict subset rises measurably above ~0 (the exact head-saturation metric B3's
  offline gate reconstruction computed — reuse collision_split.py / the gate reconstruction harness), AND
  (ii) dense-tier success (esp. d0.16) lifts further than B3's +4.09pp-over-baseline — WITHOUT giving back
  the d0.12 gain or regressing the low-density (δ≈0-dominated) bands. A composite rise without the
  gated-conflict clearance-delta moving = the supervision didn't fix the head (then the bottleneck is
  myopia/capacity, the part-7 fallback).
- **Realization note (offline, no online expert needed)**: the gate already identifies the conflict
  subset, so this is implementable as a static per-sample loss weight in the existing offline trajectory
  BC trainer (train_nudge_trajectory.py) — DAgger-family work (HG-DAgger) is the conceptual precedent for
  concentrating supervision on the gated near-collision states, NOT a requirement to add an interactive
  loop. Keep it offline to preserve attributability and the matched-baseline comparison.
- **Fallback hypothesis (documented, NOT this batch)**: if Focal-R rebalancing saturates without moving
  the gated-conflict clearance delta, the bottleneck is the single-δ MYOPIA (10%→25% neighbor
  displacement, scaling with density). The field fix (Future-Oriented Navigation, arXiv 2505.00237) is
  multi-step / multi-waypoint corrective output + neighbor-grouping — that is a SEPARATE second axis for a
  later batch, per kkanbu's single-axis-attribution caution.
- **Distinct from the velocity-paradigm ceiling**: reaffirm B3's verdict — this residual is a fixable
  head OUTPUT-COVERAGE limit (room existed, gate fired), NOT the d06-B2/d10-B3/d11-B3 frozen-loco
  closing-speed brake wall. The Focal-R lever is the right tool only because the limit is supervision
  coverage, not physics.
