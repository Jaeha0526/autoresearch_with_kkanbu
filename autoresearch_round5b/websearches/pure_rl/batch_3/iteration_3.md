# Iteration 3 — Stream `pure_rl`, Batch 3

## Search rationale
Both levers are now well-supported (iters 1-2). The remaining gap is the chief DESIGN RISK the brainstormer must price in: B2 part 7 and the falsification clause warn that extending the horizon / adding anticipatory caution risks OVER-CAUTION (rising timeout / freezing) — the reverse of B2's 0%-timeout collision failure. Probe (1) how dense-nav work avoids the freezing/over-conservative failure while extending safety margin, (2) concrete TTC/lookahead-horizon selection guidance, (3) the predictive-occupancy AUXILIARY head as the bridge between lever (a) reward-horizon and lever (b) perception.

## Search terms used
1. "freezing robot problem over-conservative reinforcement learning reward shaping dense navigation timeout avoid"
2. "choosing time-to-collision threshold lookahead horizon collision avoidance how far ahead brake static obstacles"
3. "occupancy prediction auxiliary loss anticipatory navigation policy static cluttered environment reinforcement learning"

## Findings

### Term 1: avoiding over-caution / freezing while extending margin
- [arXiv 2603.06729] "Don't Freeze, Don't Crash: Extending the Safe Operating Range of Neural Navigation in Dense Crowds" — **directly load-bearing for the design risk:** uses POTENTIAL-BASED reward shaping (policy-invariance preserved) with DENSITY-ADAPTIVE scaling + a DENSITY-INVARIANT observation encoding (distance-sorted KNN slots); maintains FREEZING <1% AND goal-reaching >98% in the OOD (denser-than-train) regime. Tracks freezing-rate / timeout explicitly as the conservative-failure metric. Shows it is possible to add anticipatory caution AND keep timeout near-zero — the exact balance the pure_rl-B2 falsification clause demands. URL: https://arxiv.org/html/2603.06729
- [arXiv 2408.03029] "Highly Efficient Self-Adaptive Reward Shaping for RL" — adaptive shaping magnitude to avoid mis-tuned over/under-caution. URL: https://arxiv.org/html/2408.03029v1

### Term 2: TTC threshold / lookahead-horizon selection
- [Automotive collision-avoidance patents, e.g. US12236786, US10300912] — concrete transferable design patterns (dynamic-obstacle on-road context, lower confidence): MULTI-STAGE TTC thresholds (a higher "warning" TTCw triggers a soft response, a lower "actuation" TTCa triggers hard braking) rather than a single gate; and "when the vehicle is TURNING the time-reference threshold is set SHORTER than when traveling straight" — i.e. modulate the horizon by maneuver state. Suggests a graded/soft TTC reward (ramp, not a hard gate) and possibly heading-dependent horizon. URLs: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12236786 ; https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10300912
- Reported rule-of-thumb: human drivers initiate braking before TTC ~4s; standard ADAS actuation thresholds ~6s (scene-scaled). Order-of-magnitude only; our quadruped speeds/scales differ. (from search snippet, NHTSA 18esv-000381)

### Term 3: predictive-occupancy auxiliary head (a<->b bridge)
- [US Patent 11074481 / DeepMind UNREAL-style] "Environment navigation using RL" — a GEOMETRY-PREDICTION network predicts an environment feature (e.g. DEPTH) from a policy intermediate output; a geometry-based AUXILIARY LOSS is backpropagated INTO the action-selection policy network. Confirms the in-scope bridge: an occupancy/geometry-prediction auxiliary head around the immutable core (sec 12.8 free) makes the shared representation anticipatory without touching the eval pipeline. URL: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11074481
- [arXiv 2011.03981] "Learning-based 3D Occupancy Prediction for Autonomous Navigation in Occluded Environments" — predict occupancy of UNKNOWN/occluded space; the anticipation-by-prediction principle for static cluttered fields. URL: https://arxiv.org/pdf/2011.03981
- [PMC12907402] transformer motion-forecast + Safe-RL — uses a CBF shield at execution (OUT OF SCOPE here: eval immutable, no inference-time filter); cite only for the occupancy-feature-injection idea, not the shield. URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12907402/

## Interpretation (1-3 sentences)
The over-caution risk is manageable and has a concrete recipe: POTENTIAL-BASED shaping (preserves the optimal policy) with DENSITY-ADAPTIVE scaling keeps freezing/timeout <1% while extending OOD safety margin (2603.06729), and a SOFT/graded or multi-stage TTC trigger (warning vs actuation) is preferable to a hard distance gate. The "predictive geometry/occupancy auxiliary loss backpropagated into the policy" (UNREAL-style, 11074481) is the clean a<->b BRIDGE: an in-scope auxiliary head (sec 12.8 free) that builds the anticipatory representation lever (b) wants while staying within reward/architecture-around-core rules and never touching the immutable eval pipeline.

## Note
Field context for both candidate levers (a anticipatory/TTC horizon-extension; b perception/auxiliary-prediction head transfer into PPO) plus the over-caution design risk and the a<->b bridge is now sufficient for the brainstormer. Recording ENOUGH; stopping at iteration 3 (cap 5 not reached). Reason: each of the three open questions in summary_so_far now has at least two independent supporting sources and a concrete, in-scope design recipe.
