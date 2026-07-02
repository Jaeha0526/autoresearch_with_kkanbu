# Summary So Far — Brainstormer, Stream `d09`, Batch 1

## 1. This stream-batch's websearch findings
(from `websearches/d09/batch_1/report.md`, kkanbu-led territory pick + 3 hardening searches)
- kkanbu committed territory **(c) generative / predictive obstacle-GEOMETRY auxiliary** around the frozen (512,256,128) core MLP; explicitly RULED OUT (a) world models and (b) transformer backbone as capacity plays and (d) perceptual-symmetry hysteresis as solved-but-instrumented. [report.md "For the brainstormer"]
- **Ni et al. 2024** "When does Self-Prediction help?" (arxiv 2406.17718) — formal account of WHEN a self-prediction auxiliary helps vs reconstruction; use it to argue a priori the predictive head should help. [iteration_1.md Term 1]
- **Fang et al. 2023** (arxiv 2310.06089) — DECISIVE: predictive auxiliaries carry generalization at SMALLER capacity, disentangling predictive-gain from representational slack; this is the ablation shape kkanbu wants. [iteration_1.md Term 2]
- **GBlobs** (2503.08639) = local-structure→cross-domain-generalization precedent; **ATPPNet** (2401.17399) = concrete temporal-LIDAR-prediction head template. [iteration_1.md Term 3]

## 2. Project conventions for this stream (program.md §12.6 / §12.8, verbatim)
- §12.6: "**d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate territories: world models (DreamerV3 family), transformer policy backbones, generative obstacle prediction as auxiliary task, episode-50 universal-failure mitigations."
- §12.6: "d08-d09 slots are **anchorless** (`card.anchor_reference = null`); the bar is the card's `expected_falsification` clause, not a paradigm anchor."
- §12.6: "The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the 'hypothesis falsified at single-seed level' clause that lets a paradigm-discovery slot stop at seed 1 without ad-hoc orchestrator discretion."
- §12.8: "only auxiliary modules around the immutable core MLP are free"; "Specifying a non-default LIDAR architecture is a kkanbu-available design decision ... assuming it doesn't violate the core-MLP immutability — auxiliary perception heads around the core are free."
- §12.8: "**Attention** (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather than structural invariance." (the d09 A/B baseline)

## 3. Within-stream prior cards (R5)
None. `experiment_cards/d09/` is empty; no `state/anchors/d09.json` (anchorless by construction). This is batch 1 of a fresh exploration. A prior d09 batch-1 attempt (territory (d) perceptual-symmetry) died before persisting and was superseded by this genuine kkanbu-reached re-fire on territory (c). No prior in-stream result to benchmark.

## 4. Cross-stream R5 cards relevant to this stream
None complete. The load-bearing cross-stream relation is the **distinctness constraint vs sibling d08**: d08's batch-1 (`websearches/d08/batch_1/report.md`) committed a **contrastive density-invariance auxiliary loss** wrapping the frozen core, with a reserved later mechanism = PointConv/KDE **density-reweighted encoder**. d08 OWNS the density-invariance-representation territory. d09 must NOT re-attack density-invariant encoding; d09 owns **predictive-local-geometry-as-structural-prior**.

## 5. Reopen candidates in this stream
None.

## 6. What is UNKNOWN (the questions kkanbu's proposal must resolve)
1. **Exact predictive target**: future/occluded LIDAR-occupancy ring (temporal one-step-ahead a la ATPPNet) vs local point-geometry descriptor (GBlobs-style) — which gives the cleaner falsifiable mechanistic story for OOD density survival, framed as LOCAL GEOMETRIC STRUCTURE (NOT density-invariance, which is d08's)?
2. **Capacity-matched ablation shape**: how to toggle the predictive objective ON/OFF while holding representational slack (param count / latent width) FIXED, so any dense-density gain attributes to the predictive MECHANISM not extra capacity (Fang 2023 ablation shape). Concretely: does the OFF arm keep the same auxiliary-head parameter count (e.g. head present but loss weight 0, or head replaced by an untrained/identity-capacity twin)?
3. **Single-variable A/B isolation**: confirm the A/B is one variable vs the LIDAR-Attention + action-history baseline, under immutable single-density δ=0.04 / no-curriculum control, with the sharp falsifier = OOD dense-density composite (weighted 0.08–0.16) MUST move.
4. **Concrete recipe**: which paradigm trainer hosts the auxiliary (PPO pure_rl? a PIL student?), loss weight, auxiliary-head dims, and what differs from the baseline config — all respecting the 8 §5 immutables.
