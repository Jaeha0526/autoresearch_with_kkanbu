# Summary so far — Stream `d09`, Batch 4

Stream class: **new / paradigm-discovery** (anchorless). d09 is the paradigm-discovery
stream for *safety mechanisms* against the δ0.16 OOD-tail. No `state/anchors/d09.json`
exists; the standing reference is the **d09 OFF baseline composite ≈ 77.6** (PIL-control
LIDAR-attention, k=3 action-history velocity student; ~69% success @ δ=0.16). Any claim
within seed noise of that figure is not a meaningful improvement.

## Current state relevant to this stream (from cards)

All three prior d09 batches are **FALSIFIED**:
- **B1** — perceptual/occupancy aux head into the shared trunk → capacity-theft, falsified
  (re-derive from `experiment_cards/d09/batch_1/`).
- **B2** — clearance-aware / post-hoc-filter SHAPE falsified; mechanism analysis localized the
  smoking gun to a *control* deficit: lost vx-braking at the ~0.75 m danger shell and a halved
  turn-away gradient (d|vyaw|/ddist −0.120→−0.061) at high density.
- **B3** — CCBF safety-VALUE head with value-gradient shaping at λ=1.0 written into the
  policy-head weights. **Catastrophically falsified** (single-seed terminal per §4.4). Quoted
  from `experiment_cards/d09/batch_3/B3.json`:
  - Dominant failure (part 5): collision-dominated broad collapse — 89–95% collision at EVERY
    density (1–5% success), 0% timeout, density-FLAT not OOD-concentrated. Composite 2.85 ≪ 77.6.
  - Mechanism (parts 6–7): a **weight-level INPUT-GAIN pathology**. The value-gradient at the
    policy head inflated the load-bearing vx (brake/forward) input-gain ~1.5–1.9× *even
    on-manifold*, and AWAKENED the BC-frozen vy strafe DOF (vy-row ×44–66). Structural from the
    first shaping step (no salvageable λ-anneal window); not curable by freezing vy alone
    (vy-masked opnorm stays ×1.42, vx-row carries the blow-up). Worst in the OOD near-empty
    (>3m-clearance) arenas where the demos have ~zero coverage.

**Part-7 direction for B4 (kkanbu, verbatim intent):** attack the **OOD-coverage root cause**, not
the safety objective. Augment the training demos to cover the OOD near-empty / >3m-clearance
regime so the BC trunk is anchored where it currently free-runs; re-establish the **OFF baseline
alone** (no value head, no shaping). HOLD eval-time CBF projection (inference-time safety filter,
no training shaping) as a B5 fallback. REJECT gated/trust-region in-training shaping (B3 proved
in-training value-gradient shaping is structurally unsafe here — vx-row blows up independent of
any gating).

## Relevant prior websearch findings (batches 2–3)

- B3 report surfaced offline/BC-trainable safety values (V-OCBF 2512.10822; CCBF 2505.00908 —
  needs mixed success+collision demos) and reach-avoid values (ABS 2401.17583; Hsu RSS2021
  2112.12288). These are now de-prioritized as TRAINING shaping (B3 killed that shape) but
  several are re-importable as **eval-time / inference-time filters** (the held B5 option).
- B3/B2 also flagged density-augmentation literature (ECCV2024 DDFE 2312.12098) — but note the
  HARD constraint: train density is fixed at δ=0.04 and curriculum is disallowed; the legal move
  is augmenting the *demo state coverage* (clearance regime), built as a *derived* dataset, NOT a
  multi-density training curriculum and NOT editing canonical v5_clean.

## Known open questions for B4

1. How do others get safe/anchored BC behavior in regimes the demos **don't cover** (off-manifold
   / near-empty states) — coverage augmentation, off-distribution state synthesis, DAgger-style
   relabeling, conservative/DR-BC?
2. Is the disease the safety mechanism or the zero off-manifold coverage? B4 isolates this by
   augmenting coverage with NO safety objective.
3. What inference-time CBF/projection safety filters (no training shaping) are deployable as the
   B5 fallback, for context only?

## HARD constraints to keep in the brainstormer's view
LIDAR-only student; frozen locomotion; core MLP (512,256,128) immutable; V5 env; **train only at
δ=0.04**; do NOT modify canonical v5_clean (a *derived/augmented* dataset built from it is allowed,
as d08/pil_control do); no curriculum.
