# Summary So Far — Brainstormer, Stream `d07`, Batch 2

## 1. This stream-batch's websearch findings
- **Territory committed: the ANGULAR-MOTIF HOLDOUT** (websearch `report.md`, "For the brainstormer"). kkanbu chose territory (b) over (a) "push DAgger-only further", which it called benchmark-grinding that never resolves coverage-vs-invariance. The d07-B2 slot must be a **PVR-style scene-motif sub-family split** (construction (ii)), NOT an input-degradation / angular-band mask (construction (i), explicitly rejected as testing missing-bearing robustness, not compositional generalization). [websearch `iteration_2.md`]
- **PVR template** ([arXiv 2107.12580]): partition local angular obstacle-motif arrangements into mutually-exclusive train/test sub-families so each motif is individually seen at delta=0.04 but the *combination/arrangement* is held out; train armA-style DAgger on the union at delta=0.04, evaluate the complementary motif family at the heavy OOD tail (delta0.12/0.16, the weighted bands). Invariant circuit -> survives on held-out motifs; memorized union -> collapses.
- **ID metrics are disqualified as the falsifier** ([grokking-transferability 2601.09049, load-bearing]): memorizing and generalizing circuits trace identical paths in-distribution and diverge only OOD -- so B1's "armA looks invariant" ID response surfaces cannot distinguish them; only the holdout/OOD probe can. kkanbu flagged this as the validating reason to build the holdout.
- **Provably-fair split + verdict shape**: use the scene-similarity transferability metric ([2306.04910]) to quantify the held-out motif's distance from training motifs (guard against accidentally trivial / accidentally impossible). kkanbu REFUSES the clean memorized-union-vs-invariant dichotomy ([2510.16322 caveat]): memorization-as-substrate is acceptable; the verdict rests on OOD competence on the complementary family + an efficiency signature ([circuit-efficiency 2309.02390], generalizing solution = more parameter-efficient / larger logits per param norm), NOT on "was memorization involved." Fold the cheap internal-state probe ([2506.21551]) in as a SECONDARY corroborating diagnostic, never the falsifier; probe/holdout disagreement is itself the interesting anomaly.

## 2. Project conventions for this stream
Verbatim from program.md section 12.6 (d06-d09, kkanbu-led exploration):
> - **d06-d07**: combination / improvement of the paradigm streams.
>   Cross-paradigm hybrids (e.g., offline->online), architectural extensions on
>   top of a paradigm result, or transfer of a paradigm mechanism to another
>   paradigm. Kkanbu picks freely. Because streams run in parallel (section 4.2),
>   batch-1 designs from paradigm *priors* (blind to siblings); batches 2-4
>   fold in whatever sibling results have completed.

Verbatim from program.md section 5 (the immutable most at risk here -- no-curriculum):
> - **Training distribution is fixed throughout training (no curriculum
>   learning).** The training-time obstacle density (delta=0.04), room size
>   (30x30 m), obstacle generation parameters, reward weights, and goal
>   distribution must not vary across training steps within a single run.
>   Optimization-side schedules (LR, warmup, batch size, exploration noise
>   / entropy coefficient) are permitted -- these are not curriculum.

Anchor: per ADR 0009 d07 (hybrid) references paradigm anchors. d07-B1 set `anchor_reference=[privileged_rl]` (composite **85.83**, delta0.16=64.0, non-provisional, `state/anchors/privileged_rl.json`). The within-stream champion d07-B1 armA (DAgger-only) = **87.28** (3-seed CI [86.89, 88.00], CI-cleanly above the anchor +1.45 pp) is the baseline the holdout interrogates.

## 3. Within-stream prior cards (R5)
- **d07-B1** (`experiment_cards/d07/batch_1/B1.json`) -- category "distill-DAgger-with-invariance-head, coverage-vs-invariance factorial"; **status complete, 3seed_complete**. Verdict: 2-cell coverage-matched A/B at fixed delta=0.04. **armA (raw-LIDAR DAgger-only) = 87.28** (CI-clean > privileged_rl anchor 85.83; recovers +10.3 pp of the delta0.16 cliff: 74.3% vs 64.0%) -- the cross-stream champion. **armB (APRL KNN invariance head) = 75.74, FALSIFIED in the wrong direction** (Delta = armB-armA = -11.54, CI [-13.50, -9.33]); mechanism = angular-fidelity bottleneck (KNN-slot summary discards fine per-direction bearing geometry; armB val loss 2.8x armA; tail collision doubles).
- **Part 7 (`7_gap_and_future`) flips the open question** verbatim: *"is armA's on-policy DAgger circuit ALREADY a genuinely density-invariant reactive circuit, or a memorized union of delta=0.04 angular patterns that happens to generalize?"* B1 part 7 recommends the holdout: *"restrict delta=0.04 scenes to a sub-family of local angular motifs, then evaluate whether delta=0.16 competence survives on held-out motifs. Invariant circuit => survives; memorized union => collapses on unseen angular configurations."* -- This is exactly the B2 territory the websearch committed to. armA is the recipe to re-run with a motif-family held out.

## 4. Cross-stream R5 cards relevant to this stream
- **d07-B1 part 7 cross-stream lesson (d07 x d11)**: both d07 and d11 target the SAME privileged_rl delta0.16 weak spot. d11 (discounting-down/horizon-shorten) does NOT fix it (myopia is the wrong direction for a long-range cliff); d07 armA on-policy DAgger DOES (+9 pp). Lesson recorded: the cliff is an on-policy covariate-shift / reactive-fidelity problem, not a temporal-credit problem. Informative as context for why the B2 holdout interrogates the *armA reactive circuit*, not a re-weighting.
- d09-B1 (occlusion-completion aux head A/B), d10-B1 (PPO entropy-cost tuning) -- touch the same delta-tail weak spot but via different mechanisms; not directly informative to the B2 holdout design. No other sibling part-7 directly attacks the d07 motif-holdout question.

## 5. Reopen candidates in this stream
None. d07-B1 `reopen_candidate: false`; armB (APRL head) is explicitly declared dead-for-this-encoding (part 7), not a reopen candidate. B2 is a fresh diagnostic slot on the armA champion.

## 6. What is UNKNOWN (the questions kkanbu's B2 proposal must address)
1. **Is armA's delta0.16 competence genuine density-invariance or a memorized union of delta=0.04 angular motifs?** This is the single question B1 part 7 flipped to and the websearch committed the slot to. ID metrics cannot answer it ([2601.09049]); only an OOD holdout can.
2. **How is the motif sub-family split CONSTRUCTED so it is provably fair** -- each angular obstacle-motif individually seen at delta=0.04, the held-out *arrangement* genuinely novel-but-reachable (not trivially easy, not impossible)? What concretely is an "angular obstacle motif" in the V5 forest scene-generation pipeline (Poisson-spawned 0.3 m circular obstacles at delta=0.04), and how is the partition defined on it WITHOUT changing density, room size, or obstacle params (immutable #8)? The split is a property of WHICH delta=0.04 scenarios the DAgger buffer samples.
3. **What is the exact single axis?** Presumably: trained-on-all-motifs (= the d07-B1 armA champion recipe, the in-family arm) vs trained-with-one-motif-family-HELD-OUT (the holdout arm), both DAgger / raw-LIDAR / delta=0.04. What is held fixed (teacher = privileged_rl B0, query budget, seeds, core MLP) so the only difference is the buffer's motif coverage?
4. **What is the precise falsification clause** distinguishing genuine-invariance (held-out-motif success does NOT drop substantially vs in-family success on the held-out family) from memorized-union (it DOES drop)? What Delta threshold, on which densities (the OOD tail delta0.12/0.16), across how many seeds?
5. **Anchor reference for the slot** -- per ADR 0009 d07 references a paradigm anchor list. Which paradigm stream(s)? (B1 used [privileged_rl]; the held-out arm is still a privileged-teacher DAgger student.)
6. (Secondary, kkanbu's call) whether to fold in the internal-state probe ([2506.21551]) / efficiency signature as a corroborating diagnostic, explicitly NOT as the falsifier.

Cited paths: `websearches/d07/batch_2/report.md`, `websearches/d07/batch_2/iteration_2.md`, `experiment_cards/d07/batch_1/B1.json` (parts 5/6/7), `state/anchors/privileged_rl.json`, `program.md` section 5/12.6.
