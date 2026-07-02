# Summary So Far — Brainstormer, Stream `d09`, Batch 1

Stream class: `new` (totally-new idea, anchorless). No batch-0 card exists for d09.
`anchor_reference = null`; the bar is the card's `expected_falsification` clause.

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/d09/batch_1/report.md` (3 iterations, 9 searches).
- **Recommended distinct direction: a "density-invariance regularization" paradigm.** Train at the
  fixed δ=0.04 demos but apply on-the-fly **LIDAR observation augmentation simulating other densities**
  (beam dropout / resampling à la Random-Beams / Learnable-Point-Drop + range jitter) plus an
  **explicit invariance/consistency loss** (DrAC / SVEA style) so the policy's features/outputs stay
  stable across density-shifted *views* of the same scene. Hypothesis: density-invariant features →
  better OOD survival at δ≥0.08.
- **Load-bearing framing**: the augmentation must be an OBSERVATION-space regularizer (input
  perturbation + consistency penalty), NOT environment density domain-randomization. Obstacle
  generation, room, reward, and goal distribution all stay fixed at δ=0.04, so §5 "fixed distribution /
  no curriculum" is honored. DrAC / SVEA / density-resampling are precedent that this is *regularization*,
  not a distribution change. This is the single most contestable point and must be worded explicitly.
- The whole mechanism lives around the immutable core MLP: the consistency loss is an auxiliary term;
  any density head/projection is an auxiliary module — the (512,256,128) core is untouched.
- Paradigm-agnostic = high transfer value (the §1 goal): DrAC/RAD is PPO-native, and the consistency
  loss ports cleanly to BC / IQL, so a positive *or* null result transfers across paradigms.
- Falsification handle the websearch supplied: "density-invariance regularization yields no composite
  gain over the un-augmented baseline at OOD (δ≥0.08) beyond the ±0.3pp floor" → clean single-seed kill
  per the §4.4 paradigm-discovery clause.
- Citations include DrAC (arxiv 2006.12862), SVEA-style consistency, Random-Beams/Learnable-Point-Drop
  LiDAR aug (arxiv 2407.02286), DDFE multi-density (2312.12098), density-resampling DG (2311.10845).

## 2. Project conventions for this stream (verbatim)
From program.md §12.6 (d08–d09):
> "**d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate territories: world models
> (DreamerV3 family), transformer policy backbones, generative obstacle prediction as auxiliary task,
> episode-50 universal-failure mitigations. d08-d09 slots are **anchorless** (`card.anchor_reference =
> null`); the bar is the card's `expected_falsification` clause, not a paradigm anchor. The mechanical
> cratered gate of §4.4 governs seed-2+3 launch — including the 'hypothesis falsified at single-seed
> level' clause that lets a paradigm-discovery slot stop at seed 1 without ad-hoc orchestrator discretion."

From program.md §12.8 (architecture conventions, apply across all paradigms):
> "**PointNet** (set view): permutation-invariant; density-invariant by construction. ... **Attention**
> (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather
> than structural invariance. ... Specifying a non-default LIDAR architecture is an available design
> decision in any stream's slot proposal (assuming it doesn't violate the core-MLP immutability —
> auxiliary perception heads around the core are free)."

From program.md §13.1 (the one question):
> "How do we get a neural-network policy to do the right thing in situations it has never seen, instead of
> memorizing the training conditions? ... The goal is **the smallest gap between in-distribution and
> out-of-distribution performance**."

## 3. Within-stream prior cards (R5)
None. d09 has no batch-0 card and no prior batches (`experiment_cards/d09/` does not exist; this is
batch 1 of a totally-new stream). No `state/anchors/d09.json`.

## 4. Cross-stream R5 cards relevant to this stream
No completed cross-stream cards yet reference d09 (all 11 streams run in parallel from t=0, ADR 0012;
batch-1 designs from priors only). Relevant *anchor* reference points that exist:
`state/anchors/pil_control.json` (composite 78.72, single-seed, NON-provisional; per-density: δ=0.04 92%,
δ=0.08 83%, δ=0.12 70%, δ=0.16 62%, obs_dim 66 / action_history_len=0). This is the natural internal
baseline-curve sanity check for a BC-substrate experiment, though d09 itself stays anchorless.

## 5. Reopen candidates in this stream
None (no prior d09 batches).

## 6. What is UNKNOWN
- **Q1 (central):** Does enforcing invariance to *simulated* density-shifted LIDAR views — without ever
  changing the env density — actually move OOD success at δ≥0.08, or do BC policies already learn
  density-robust features so the regularizer is a no-op? This is the headline unknown.
- **Q2 (mechanism):** Is *output*-consistency (match actions across clean vs augmented views) enough, or
  is *feature*-consistency (penultimate-layer alignment) required to get density-invariance? Start with
  output-consistency (zero architecture change, cleanest core-MLP compliance).
- **Q3 (augmentation design):** Which LIDAR perturbation best spans the density manifold — beam
  occlusion (lower random beams = denser) + beam clearing (raise random beams = sparser) + range jitter?
  What perturbation fraction p and consistency weight λ avoid degrading in-distribution fit at δ=0.04?
- **Q4 (immutable boundary):** Can the augmentation be defended as observation-space regularization
  (a fixed input-noise distribution applied at every step) rather than env density-randomization or a
  curriculum? This is the load-bearing framing question for the §5 self-check.
