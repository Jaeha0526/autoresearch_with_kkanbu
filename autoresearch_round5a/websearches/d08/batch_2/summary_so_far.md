# Summary So Far — Stream `d08`, Batch 2

## Current state relevant to this stream

d08 is **anchorless** (no `state/anchors/d08.json`); the bar is each batch card's
`expected_falsification` clause, not a numeric composite anchor. The thesis (committed in
batch-1, see `websearches/d08/batch_1/report.md`) is **induce density-invariance by training
OBJECTIVE, not by data coverage** — an auxiliary objective wrapping the frozen (512,256,128)
core MLP on a LIDAR-Attention BC student, since the training density is fixed at δ=0.04 and the
real test is the OOD-dense tail (δ→0.16).

**d08-B1 result (DECISIVELY FALSIFIED)** — from card
`experiment_cards/d08/batch_1/B1.json` parts 5/6/7:
- InfoNCE count-perturbation **contrastive auxiliary** (aux) vs matched no-aux LIDAR-Attention BC.
  Positives = re-raycast LIDAR of a count-perturbed (drop/add U[0,0.5] obstacles) copy of the SAME
  δ=0.04 scene; negatives = other scenes in batch.
- Composite: **aux 34.22 vs noaux 83.06 = −48.83 pp** (collision-dominated, GLOBAL not OOD-only;
  SR gap −30 pp already at δ=0.01, widening to −54 pp at δ=0.16).

**Dominant failure MECHANISM (part 6, 3-turn probe):**
- The auxiliary did NOT strip obstacle COUNT (count weakly encoded in BOTH arms: aux R²=0.113,
  noaux 0.264). It stripped the **safety-relevant nearest-obstacle CLEARANCE**: clearance-probe
  R² aux **0.018** vs noaux **0.417** (noaux even beats a raw-LIDAR baseline 0.450; aux falls
  below it — it actively destroyed a feature noaux built).
- Behavioral closure: **inverted braking law** — aux commands peak forward vx (1.079) at the
  CLOSEST clearance bin (0–0.2 m), under-steers near obstacles → 4.5× time in <0.3 m danger zone,
  4.5× collisions at higher closing speed.
- ROOT CAUSE (data-level, narrow): count-perturbation positives genuinely move clearance
  (mean |Δclearance| = 0.33 m); the InfoNCE invariance target's clearance-axis component tracks
  that change (corr 0.83) while being frac≈0 of total displacement energy. Forcing count-
  invariance therefore ZEROES the entangled clearance axis. The conflict is REAL but NARROW and
  IDENTIFIABLE.
- CONFOUND: BC-val-loss-selected `best/` checkpoint (586k) sits in the clearance-collapsed regime
  (clearance R² was ~0.36 at step 250k → 0.018 at 500k → 0.001 at 600k). BC val loss is
  clearance-blind (δ=0.04 val frames are predictable from goal-following alone), so checkpoint
  selection itself picked the clearance-dead model.

## The B2 thesis (card part 7)

The thesis is NOT wounded — the **TARGET** is. A "count-invariance" contrastive objective is not
actually invariant to count; it entangles clearance. **d08-B2 = CLEARANCE-PRESERVING POSITIVES:**
construct contrastive positives by perturbing ONLY FAR / non-k-nearest obstacles so Δclearance→0
BY CONSTRUCTION — buying count / far-clutter invariance WITHOUT touching the safety (nearest-
clearance) axis. **Two-sided falsifier**: must (a) recover the OOD-dense composite gain AND
(b) keep the nearest-obstacle-dist probe R² intact. Plus fix checkpoint-selection-on-clearance
(don't select `best/` on a clearance-blind BC val loss).

## Relevant prior websearch findings (batch_1 report)

- Contrastive-RL family (InfoNCE/MI aux) DOES confer invariances & OOD robustness in closed control
  loops (ADAT/C2RL). Single-scene positive pairs are cheap (DepthContrast/PointContrast two views;
  Poisson-disk subsampling). Density-invariant point-cloud encoders exist (GCL, Invaria, PointConv
  KDE-reweight). [batch_1 report.md citations]
- These established the *mechanism is plausible*; they did NOT address the failure mode B1 hit
  (invariance objective destroying an entangled safety feature).

## Known open questions (B2 territory)

1. **Feature-preserving contrastive positives**: prior art on constructing positives that are
   invariant to a nuisance axis while PRESERVING a designated safety/task-critical feature?
2. **Shortcut / feature-suppression in contrastive learning**: the general failure mode of an
   invariance objective destroying a task-relevant feature entangled with the nuisance axis.
3. **Selective / partial invariance**: invariance to far/background clutter but sensitivity to
   near/foreground obstacles (foreground-aware augmentation in navigation).
4. **Safety-aware model/checkpoint selection** that is NOT blind to the clearance feature (vs raw
   BC val loss).
