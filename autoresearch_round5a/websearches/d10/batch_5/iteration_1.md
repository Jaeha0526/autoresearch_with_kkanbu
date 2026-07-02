# Iteration 1 — Stream `d10`, Batch 5

## kkanbu's request

kkanbu (session 2b4b655d-b5b1-452d-8cc1-2cd88dd036b3, learn=False) ruled explicitly on the legality
tension and gave 3 terms. Verbatim answer:

> First, on (a): yes, elevated/mixed-density rollout collection is a §5 violation, and I'd be strict
> about it precisely because §5 is the scientific control I built the whole stream around. The single
> fixed training density exists to strip away the 'it just saw enough variety' explanation — the moment
> training touches δ>0.04, any surviving conflict competence is contaminated by exposure and I can no
> longer claim it's a genuinely learned invariant. That's not a rule to lawyer around; it's the
> load-bearing wall.
>
> So the legal move has to keep every rollout at δ=0.04 and change WHICH states get corrected, not the
> world the student lives in. The mechanism you triangulated is clear — it's a coverage-in-the-buffer
> problem, not a density problem — so the right lever is buffer composition: prioritized/importance-
> reweighted replay of the rare tail (clearance<0.8m & closing>0.22) that DOES occur, however sparsely,
> in legal δ=0.04 rollouts, mapped onto an existing sampling-temperature or replay-priority scalar.
> That's tunable, it's not a new loss or module, and the coverage histogram tool can falsify whether it
> actually lifts tail visitation off 0.18%. The honest open question I'd want field context on is
> whether 0.18% is even enough raw signal to reweight, or whether you need derived/adversarial
> conflict-state synthesis at the same density budget to manufacture more tail without ever leaving
> δ=0.04.

(graph confidence 0.787; llm_confidence 0.72; not flagged.)

## Search terms used
1. "prioritized experience replay DAgger imitation learning rare state coverage"
2. "importance sampling correction distribution shift imitation learning safety-critical tail states"
3. "on-distribution data augmentation adversarial obstacle placement fixed-density robot navigation distillation"

## Findings

### Term 1: "prioritized experience replay DAgger imitation learning rare state coverage"
- [Schaul 2016] "Prioritized Experience Replay" (ICLR) — samples minibatches ∝ (power of) TD/loss error and corrects the induced bias with an **importance-sampling weight**; PER is exactly a *scalar-controlled buffer-composition* knob (priority exponent α, IS-correction β). URL: https://arxiv.org/pdf/1511.05952
- [planner cloning 2020] "Learning visual servo policies via planner cloning" — adapts PER to **DAgger/IL by prioritizing aggregated samples by the magnitude of the cross-entropy loss**; reported to sometimes improve cloning and "never observed to hurt." URL: https://arxiv.org/pdf/2005.11810 (WebFetch failed twice with transient domain-verify error; finding sourced from WebSearch snippet, not fabricated).
- [Hoftijzer 2025] "ASkDAgger: Active Skill-level Data Aggregation" — introduces **Prioritized Interactive Experience Replay (PIER)** that prioritizes replay by **uncertainty, novice success, and demonstration age**. WebFetch (abs) confirmed the three prioritization dimensions but the abstract does not state whether it is a scalar over an existing buffer vs a new module, nor tail-coverage numbers. URL: https://arxiv.org/abs/2508.05310
- [EmergentMind] survey entries confirm replay "acts as an implicit planning engine" ensuring rare/low-probability transitions get updated sufficiently — the mechanistic basis for reweighting a 0.18% tail. URL: https://www.emergentmind.com/topics/experience-replay ; https://www.emergentmind.com/topics/dataset-aggregation-dagger

### Term 2: "importance sampling correction distribution shift imitation learning safety-critical tail states"
- [MPC-SafeGIL 2025] "Safety-Aware Imitation Learning via MPC-Guided Disturbance Injection" — injects sampling-MPC-computed **worst-case adversarial disturbances at the AGENT STATE/ACTION level during data collection, WITHOUT altering the environment**, exposing the expert to safety-critical near-failure scenarios so the policy learns recovery. Directly relevant to *manufacturing conflict/near-collision states without changing obstacle density*. Validated on quadruped locomotion + navigation. WebFetch (abs) confirmed the world-invariant, agent-level injection; did not confirm a single tunable scalar. URL: https://arxiv.org/abs/2508.03129
- [verl docs] "Rollout Correction" — uses **importance-sampling weights + rejection sampling** to correct distribution shift between data-collection and training policies. Confirms IS-reweighting is the standard correction primitive. URL: https://verl.readthedocs.io/en/latest/algo/rollout_corr.html
- [2508.18397] "Mining the Long Tail" — comparative study of long-tail handling; tangential but confirms tail-state under-representation is an active, named problem. URL: https://arxiv.org/pdf/2508.18397
- [2303.17010] "Specification-Guided Data Aggregation for Semantically Aware Imitation Learning" — aggregates DAgger data guided by a specification to over-sample semantically important (e.g. safety) states. URL: https://arxiv.org/pdf/2303.17010

### Term 3: "on-distribution data augmentation adversarial obstacle placement fixed-density robot navigation distillation"
- [ExAug 2022] "Robot-Conditioned Navigation Policies via Geometric Experience Augmentation" — extracts a 3D point cloud from EXISTING trajectories and synthesizes structured **geometric augmentations + geometric-aware penalization from the same underlying scene, no new rollouts**. Precedent for deriving conflict-state variants FROM legal δ=0.04 data. WebFetch (abs) confirmed the from-existing-geometry augmentation; did not confirm controllable near-collision density. URL: https://arxiv.org/abs/2210.07450
- [AAAI 2022] "Adversarial Data Augmentation for Task-Specific Knowledge [Distillation]" — combines adversarial augmentation directly with a distillation objective. URL: https://cdn.aaai.org/ojs/21423/21423-13-25436-1-2-20220628.pdf
- One navigation paper noted obstacle density varied 0.05–0.20 (out-of-budget for us; cited only as a negative — that regime is the §5-illegal direction). URL: https://arxiv.org/pdf/2509.18671

## Interpretation (1-3 sentences)
kkanbu delivered a hard legality ruling — elevated-density rollouts ARE a §5 violation (the fixed
density is the "load-bearing wall") — and redirected to **buffer-composition levers that keep every
rollout at δ=0.04**: prioritized/importance-reweighted replay of the sparse-but-real conflict tail,
mapped onto an existing replay-priority / sampling-temperature scalar. The field strongly supports this
as a scalar-controlled, no-new-loss knob (PER + DAgger-loss-prioritization + Specification-Guided
aggregation), and offers a second on-distribution route (MPC-SafeGIL agent-state disturbance / ExAug
geometric augmentation) that manufactures conflict states without touching obstacle density — the open
question being whether 0.18% raw tail signal is enough to reweight or whether synthesis is needed.
