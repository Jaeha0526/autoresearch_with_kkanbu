# Websearch Report — Stream `d07`, Batch 2

**Stream**: d07 (hybrid — cross-paradigm combination / improvement)
**Batch**: 2
**Total iterations**: 2 (kkanbu turns; loop closed on ENOUGH at turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (WebFetch unavailable in context-mode — WebSearch summaries only)
**Cap hit**: no (closed on ENOUGH, well under the 5-iteration cap)

## Conversation trace with kkanbu

### Turn 1
**kkanbu chose territory (b)** — the angular-motif holdout — over (a) "push DAgger-only
further", which it called a benchmark grind that never resolves coverage-vs-invariance.
It asked for field context to design the holdout rigorously, requesting:
- "compositional generalization holdout LIDAR obstacle geometry navigation"
- "memorization vs generalizing circuit grokking out-of-distribution probe"
- "angular bearing resolution ablation LIDAR beam decimation policy robustness"

**Search resolution**:
- term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: PVR (Pointer Value Retrieval) gives the canonical compositional-holdout
    recipe — partition attribute combinations into mutually-exclusive train/test so each
    attribute is individually seen but the combination is novel; the exact template for an
    angular-motif split. [cite: https://arxiv.org/pdf/2107.12580]
  - Caveat finding: a "memorized union" of motifs can be the SUBSTRATE of compositional
    generalization, not automatically a failure. [cite: https://arxiv.org/pdf/2510.16322]
- term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: grokking-transferability shows memorizing and generalizing circuits trace
    IDENTICAL paths in-distribution and diverge only OOD — so B1's ID response surfaces
    cannot distinguish them; only a holdout/OOD probe can. [cite: https://arxiv.org/html/2601.09049]
  - Supporting: circuit-efficiency — the generalizing solution is more parameter-efficient
    (larger logits per param norm). [cite: https://www.emergentmind.com/papers/2309.02390]
  - Supporting: internal-state probes detect memorization→generalization without a held-out
    test set (cheap secondary diagnostic). [cite: https://arxiv.org/html/2506.21551v3]
- term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: a scene-similarity transferability metric quantifies how far a held-out
    motif sits from the training motifs — makes the split provably fair (not trivial, not
    impossible). [cite: https://arxiv.org/pdf/2306.04910]
  - Supporting: beam-decimation studies (64→32→16→8) bound how much angular fidelity can be
    removed before reactive competence collapses. [cite: https://arxiv.org/html/2409.10824v3]

### Turn 2
**kkanbu replied ENOUGH** ([see iteration_2.md](iteration_2.md)). It committed to the
**PVR-style angular-motif scene sub-family split** (construction (ii)) over the angular-band
mask (construction (i)), with three design rulings recorded verbatim in iteration_2.md.

## Citations summary
- [Liska/Hupkes et al. 2018] "Memorize or generalize? Searching for a compositional RNN in a haystack" — https://arxiv.org/pdf/1802.06467 — used in: iteration_1 (term 1)
- [Zhang et al. 2021] "Pointer Value Retrieval: a benchmark for understanding the limits of NN generalization" — https://arxiv.org/pdf/2107.12580 — used in: iteration_1 (term 1) — PRIMARY holdout template
- [Zhang et al. 2025] "Memorizing Long-tail Data Can Help Generalization Through Composition" — https://arxiv.org/pdf/2510.16322 — used in: iteration_1 (term 1) — caveat
- [DeepMind] "Probing Emergent Semantics in Predictive Agents via QA" — https://arxiv.org/pdf/2006.01016 — used in: iteration_1 (term 1)
- [Varma/Nanda et al. 2023] "Explaining grokking through circuit efficiency" — https://www.emergentmind.com/papers/2309.02390 — used in: iteration_1 (term 2) — efficiency signature
- [2026] "Is Grokking Worthwhile? Functional Analysis and Transferability of Generalization Circuits in Transformers" — https://arxiv.org/html/2601.09049 — used in: iteration_1 (term 2) — LOAD-BEARING (ID metrics cannot separate circuits)
- [2025] "Grokking in LLM Pretraining? Monitor Memorization-to-Generalization without Test" — https://arxiv.org/html/2506.21551v3 — used in: iteration_1 (term 2) — cheap probe
- [Hou et al. 2023] "A Transferability Metric Using Scene Similarity and Local Map Observation for DRL Navigation" — https://arxiv.org/pdf/2306.04910 — used in: iteration_1 (term 3) — fairness metric for the split
- [2024] "Evaluating and Improving the Robustness of LiDAR Odometry under Real-World Corruptions" — https://arxiv.org/html/2409.10824v3 — used in: iteration_1 (term 3) — beam-decimation strength bounds
- [2025] "Robust Scan Registration for Navigation in Forest Environment Using Low-Resolution LiDAR" — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10221802/ — used in: iteration_1 (term 3) — closest-domain match

## Dead ends
- Angular-band mask / beam-decimation construction (i): surfaced and grounded, but kkanbu
  explicitly REJECTED it as the holdout design — it tests input-degradation robustness
  (missing bearings), not compositional generalization to a novel angular ARRANGEMENT. Still
  useful as a secondary robustness ablation, not the primary probe.
- No published work fuses compositional-holdout with LIDAR obstacle geometry — no off-the-
  shelf protocol exists; the brainstormer must construct the motif sub-family split.

## For the brainstormer
- **Territory committed: angular-motif holdout (NOT push-DAgger).** kkanbu rejected (a)
  benchmark-grinding the DAgger-only champion; the d07-B2 slot must build a PVR-style
  **scene-motif sub-family split**, not an input-degradation mask.
- **Construction (ii), PVR template:** define a family of local angular obstacle motifs;
  train armA-style DAgger on the UNION at δ=0.04 (each motif individually seen), then
  evaluate the COMPLEMENTARY motif family at the heavy OOD densities (δ0.12/0.16, the
  weighted tail). Invariant circuit → survives on held-out motifs; memorized union →
  collapses. [arXiv 2107.12580]
- **Verdict rests on OOD holdout competence + an efficiency signature, NOT on "was
  memorization involved."** kkanbu refuses the clean memorized-union-vs-invariant dichotomy
  ([2510.16322]); per circuit-efficiency ([2309.02390]) the generalizing solution is the
  more parameter-efficient one (larger logits per param norm) that holds on the held-out
  family. Memorization-as-substrate is acceptable; the question is what the net actually
  USES OOD.
- **ID metrics are disqualified as the falsifier.** B1's "armA looks invariant" rests on
  in-distribution response surfaces; grokking-transferability ([2601.09049]) shows memorizing
  and generalizing circuits are ID-indistinguishable and diverge only OOD — so the holdout
  OOD probe is the ONLY clean test. Design the analysis around it.
- **Make the split provably fair:** use the scene-similarity transferability metric
  ([2306.04910]) to quantify the held-out motif's distance from training motifs — guard
  against a split that is accidentally trivial or accidentally impossible.
- **Fold in the cheap internal-state probe ([2506.21551]) as a SECONDARY corroborating
  diagnostic, never the falsifier.** If probe and holdout disagree, treat the disagreement
  as the interesting anomaly, not noise.
- **Immutables honored:** all training/DAgger queries stay at δ=0.04 (motif split is WITHIN
  δ=0.04, not a curriculum); LIDAR-only student, frozen loco, (512,256,128) core; teacher =
  privileged_rl B0. Anchor reference = privileged_rl (85.83); armA DAgger-only champion
  (87.28) is the within-stream baseline the holdout interrogates.
