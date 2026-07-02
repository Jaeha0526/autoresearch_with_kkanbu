# Summary So Far — Brainstormer, Stream `d08`, Batch 1

Stream class: `new / totally_new_idea` (project.yaml). **Anchorless** by mandate
(`anchor_reference = null`); the bar is the card's `expected_falsification`
clause, NOT a paradigm anchor (program.md §12.6, §4.5 table). No batch-0 card
exists (`experiment_cards/d08*` is empty — verified).

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/d08/batch_1/report.md` (3 iterations, 9 searches).
- **Strongest "genuine" novel lever: a density-invariant set-encoder perception
  head over the 64 LIDAR beams feeding the immutable core MLP.** Point-cloud
  literature shows nets trained at one density degrade at others; PointNet++
  MSG/MRG and DPointNet/DAPNet++ are purpose-built density-adaptive operators —
  a precise match to "train δ=0.04, generalize across the 16× density sweep."
  Treat LIDAR as a set/point view; permutation + cardinality invariance =
  density-invariance *by construction*. Explicitly in-scope per §12.8 (lists
  PointNet / PointNet++), respects core-MLP immutability (aux module around the
  core). Falsifiable claim suggested by websearch: "a density-adaptive set head
  beats flat-MLP *more* at OOD (δ≥0.08) than in-distribution."
- DPointNet framing: forests are "multi-density but scale-invariant" → use
  *density-oriented* operators, not scale-oriented receptive-field growth.
- Fallback A: generative occupancy/obstacle-completion aux head (LOPR/ProxMaP/
  OccGen) — partial-to-complete hallucination from sparse LIDAR.
- Fallback B: latent-predictive self-supervision (JEPA / next-scan prediction)
  aux loss — lower-risk than a full world model.
- CAVEAT: the strongest published nav world-model (DreamerNav) gets its
  generalization from CURRICULUM, which §5 forbids. A d08 world-model route is
  meaningfully riskier for a single-seed anchorless slot; the websearch
  recommends the architectural-invariance route as primary.

## 2. Project conventions for this stream (verbatim)
From program.md §12.6 (d06–d09):
> "**d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate
> territories: world models (DreamerV3 family), transformer policy backbones,
> generative obstacle prediction as auxiliary task, episode-50 universal-failure
> mitigations. d08-d09 slots are **anchorless** (`card.anchor_reference = null`);
> the bar is the card's `expected_falsification` clause, not a paradigm anchor.
> The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the
> 'hypothesis falsified at single-seed level' clause that lets a
> paradigm-discovery slot stop at seed 1 without ad-hoc orchestrator discretion."

From program.md §12.8 (architecture conventions, all paradigms):
> "**PointNet** (set view): permutation-invariant; density-invariant by
> construction." … "**PointNet++**: hierarchical set abstraction — partially in
> scope if d08-d09 explores it." … "Specifying a non-default LIDAR architecture
> is an available design decision in any stream's slot proposal (assuming it
> doesn't violate the core-MLP immutability — auxiliary perception heads around
> the core are free)."

From program.md §5 (immutable): core policy MLP hidden sizes `(512, 256, 128)`
non-negotiable; "Auxiliary modules around the core MLP may have their own
dimensionalities — those are free." LIDAR-only perception; frozen loco; V5 env;
fixed six-density eval; ~10k demo scale; **no curriculum** (training distribution
fixed at δ=0.04 throughout; optimization-side schedules permitted).

From program.md §13.6: perceptual-symmetry / decision-stability is a
**solved-but-instrumented** problem (k=1 action history is the standing fix) —
do not re-litigate it as the central mechanism.

## 3. Within-stream prior cards (R5)
None. d08 has no batch-0 and no prior batches (`experiment_cards/d08*` empty;
`state/anchors/d08.json` absent — d08 is a derived stream with no anchor JSON of
its own, per §4.5). This is the first d08 slot.

## 4. Cross-stream R5 cards relevant to this stream
No d08-targeted part-7 references exist yet (batch 1, parallel start). For
**framing only** (NOT this stream's bar, per §4.5 anchorless rule), the sibling
paradigm anchors landed (verified in `state/anchors/`): privileged_rl 85.8,
pure_rl 83.0, pil_control 78.7, pil_trajectory 63.4, offline_rl 63.0. The
pil_control anchor is a flat-MLP velocity-BC student — it is the natural
*architecture* A/B reference (same training vehicle, flat head) for a
set-encoder perception experiment, and supplies a full flat-MLP density curve to
compute a degradation-slope comparison.

## 5. Reopen candidates in this stream
None (no prior d08 batches).

## 6. What is UNKNOWN (the questions this proposal must address)
- **Does an inductive bias of density-invariance actually transfer to OOD
  density robustness in *this* task?** §12.8 asserts PointNet is
  "density-invariant by construction," but that is an architectural claim, never
  measured on the V5 forest density sweep. The whole point of d08 (genuine
  experiment) is to test WHETHER structural set-invariance buys OOD
  generalization here — win or lose, that is a finding about why policies
  generalize across density.
- **Is the gain (if any) concentrated at high density?** A method that lifts all
  densities equally is just "a better student," not a density-generalization
  insight. The genuine question is the *shape* of the degradation curve: does a
  set head flatten the δ=0.04→0.16 drop relative to a flat-MLP head?
- **What is the cheapest vehicle to isolate the architecture's effect?** The
  perception head is orthogonal to the training paradigm; the cleanest isolation
  is to hold the training method/data/core-MLP fixed and vary only the head.
  Behavior cloning (PIL-control) on the existing 10k demo bundle is fast,
  deterministic, reuses data (no §5 scale violation), and already has a
  flat-MLP baseline curve (pil_control anchor) to compare against.
- **Plain PointNet vs PointNet++ MSG?** Multi-scale grouping is the
  "purpose-built density-adaptive" operator but adds risk for a single-seed
  anchorless first slot. Open question whether plain set-pooling already shows
  signal (cheaper, cleaner) before escalating to MSG in a follow-up batch.
