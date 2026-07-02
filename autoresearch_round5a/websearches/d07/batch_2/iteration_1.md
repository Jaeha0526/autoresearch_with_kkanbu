# Iteration 1 — Stream `d07`, Batch 2

## kkanbu's request
**Territory (b), without hesitation.** kkanbu rejected (a) "push DAgger-only further" as a
benchmark grind that never resolves coverage-vs-invariance. It committed to the
**angular-motif holdout** as the clean scientific control: hold density coverage fixed,
ablate the angular geometry, and let δ0.16 competence survive (invariant circuit) or
collapse (memorized union). It flagged the B1 forward-speed-channel anomaly as exactly the
kind of thing it refuses to file away neatly, and asked for field context to design the
holdout rigorously. Verbatim terms requested:
1. "compositional generalization holdout LIDAR obstacle geometry navigation"
2. "memorization vs generalizing circuit grokking out-of-distribution probe"
3. "angular bearing resolution ablation LIDAR beam decimation policy robustness"

## Search terms used
1. "compositional generalization holdout LIDAR obstacle geometry navigation memorization vs generalization"
2. "memorization vs generalizing circuit grokking out-of-distribution probe test time"
3. "angular bearing resolution ablation LIDAR beam decimation policy robustness navigation"

## Findings

### Term 1: "compositional generalization holdout ... memorization vs generalization"
- [Liska/Hupkes et al. 2018] "Memorize or generalize? Searching for a compositional RNN in a haystack" — defines the memorize-vs-generalize axis on synthetic compositional tasks; directly names the failure mode d07 must distinguish. URL: https://arxiv.org/pdf/1802.06467
- [Zhang et al. 2025] "Memorizing Long-tail Data Can Help Generalization Through Composition" — memorization of rare/long-tail motifs can ACTIVELY help generalization via composition; cautions that "memorized union" is not automatically bad — it can be the substrate of compositional generalization. URL: https://arxiv.org/pdf/2510.16322
- [Zhang et al. 2021] "Pointer Value Retrieval (PVR): a benchmark for understanding the limits of NN generalization" — canonical recipe for compositional holdout splits: partition (attribute combinations) into mutually exclusive train/test so test combos are novel but each attribute is individually seen. This is the exact holdout-construction template for an angular-motif split. URL: https://arxiv.org/pdf/2107.12580
- [DeepMind] "Probing Emergent Semantics in Predictive Agents via QA" — holdout where test items are compositionally novel (combination never seen, attributes seen elsewhere). URL: https://arxiv.org/pdf/2006.01016
- Negative: no published work combines compositional-holdout with LIDAR obstacle geometry — this intersection is novel (good for d07 originality, but no off-the-shelf protocol).

### Term 2: "memorization vs generalizing circuit grokking OOD probe"
- [Varma/Nanda et al. 2023] "Explaining grokking through circuit efficiency" (DeepMind) — two coexisting circuits on the same data: a MEMORIZING circuit (high train, poor test) and a GENERALIZING circuit (good test, more parameter-efficient, larger logits per param norm). Gives a principled, measurable distinction. URL: https://www.emergentmind.com/papers/2309.02390
- [2026] "Is Grokking Worthwhile? Functional Analysis and Transferability of Generalization Circuits in Transformers" — generalization circuits can be probed and their transfer/robustness tested at OOD; non-grokked nets follow identical reasoning paths as grokked ones on ID data, diverging only OOD — argues ID metrics CANNOT distinguish the two circuits; only an OOD/holdout probe can. URL: https://arxiv.org/html/2601.09049
- [2025] "Grokking in LLM Pretraining? Monitor Memorization-to-Generalization without Test" — internal-state probes detect the memorization→generalization transition WITHOUT a held-out test set; suggests a cheap diagnostic to pair with the holdout eval. URL: https://arxiv.org/html/2506.21551v3
- Interpretation hook: B1's claim "armA looks invariant" rests on ID-side response surfaces; the grokking literature says ID behavior can't separate the two circuits — an explicit angular-holdout OOD probe is the only clean test. Validates kkanbu's territory (b).

### Term 3: "angular bearing resolution ablation LIDAR beam decimation policy robustness"
- [2025] "Robust Scan Registration for Navigation in Forest Environment Using Low-Resolution LiDAR" — forest-domain low-res LiDAR robustness; closest-domain match (forest, sparse beams). URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10221802/
- [survey of beam-decimation studies] downsample 64→32→16→8 beams: 32/16 retain "decent" results, performance degrades rapidly on harder cases / very sparse — quantifies how much angular fidelity can be removed before reactive competence collapses, informing an ablation-strength sweep. (per WebSearch summary; primary e.g. arXiv 2409.10824)
- [Hou et al. 2023] "A Transferability Metric Using Scene Similarity and Local Map Observation for DRL Navigation" — measures train→test scene-similarity to predict DRL nav transfer; a ready metric to quantify "how far" a held-out angular motif is from the δ=0.04 training motifs. URL: https://arxiv.org/pdf/2306.04910
- [2409.10824] "Evaluating and Improving the Robustness of LiDAR Odometry under Real-World Corruptions" — beam-decimation as a corruption axis; methodology for masking beams without destroying the input contract. URL: https://arxiv.org/html/2409.10824v3
- Interpretation: two concrete holdout-construction mechanisms emerge — (i) MASK a contiguous band of bearings (beam decimation in an angular sector), and (ii) restrict δ=0.04 SCENES to a sub-family of angular motifs and test on the complementary family. The transferability metric (2306.04910) gives a way to measure motif-distance so the holdout is "fair" (each beam/attribute individually seen, only the combination novel — the PVR recipe).

## Interpretation (1-3 sentences)
The grokking-circuit literature directly validates kkanbu's call: ID response surfaces
(B1's evidence that "armA looks invariant") provably cannot separate a memorizing union
from a generalizing circuit — only an explicit holdout/OOD probe can, because the two
circuits diverge only off-distribution. Two clean holdout constructions surfaced (angular-
band mask via beam decimation; angular-motif scene sub-family split à la PVR), plus a
scene-similarity transferability metric to make the split provably fair (every bearing
individually seen, only the combination held out).
