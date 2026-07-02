# Iteration 3 — Stream `d09`, Batch 2

## Search rationale
Iteration 2 surfaced a §5 problem: the strongest collision lever (SAFE-GIL) needs NEW data.
So iteration 3 hunts for a FIXED-DATASET, near-obstacle-emphasis competence lever the
brainstormer can name, plus the two cleanest mechanism-matched gating precedents: (a)
SELECTIVE Jacobian / input-gradient regularization (B1 measured the LIDAR->command Jacobian
gain directly, so a saliency-targeted Jacobian penalty is the natural gated analog), and
(b) SELECTIVE augmentation-consistency (apply the consistency term to a SUBSET, not all
states/components) — the generalization of our proximity gate.

## Search terms used
1. "importance weighted behavior cloning fixed dataset upweight critical states navigation obstacle proximity"
2. "Jacobian norm regularization input gradient penalty selective applied where sensitivity spurious neural policy"
3. "selective data augmentation consistency loss applied subset of states reinforcement learning SVEA where to augment"

## Findings

### Term 1: fixed-dataset near-obstacle competence lever (IN-SPEC, no re-collection)
- [Balanced-BC, 2025] "Towards Balanced Behavior Cloning from Imbalanced Datasets" — DIRECT HIT and IN-SPEC. Names our exact pathology: "if the majority of data focuses on reaching a goal and only a few state-action pairs move to avoid an obstacle, the learning algorithm will place greater emphasis on goal reaching... underrepresented sub-policies may encode safety-critical behaviors." Fix = RE-WEIGHT important states in the BC loss on the FIXED dataset; "states closer to object interactions may be more relevant than moving around in free space"; doubling the weight for critical states improved results. This is the proximity-gated COMPETENCE lever (upweight near-obstacle samples) with NO re-collection — clean under §5. URL: https://arxiv.org/pdf/2508.06319
- [DR-BC, 2025] "Density-Ratio Weighted Behavioral Cloning" — fixed-dataset BC-loss reweighting to prioritize good behavior; reweighting-in-the-loss precedent. URL: https://arxiv.org/abs/2510.01479

### Term 2: SELECTIVE Jacobian / input-gradient regularization
- [J-SIGR, 2022] "Jacobian Norm with Selective Input Gradient Regularization" — penalizes the input->output Jacobian SELECTIVELY (regularize where saliency is spurious, via saliency maps), not uniformly. Mechanism-matched to B1's finding (B1 cut the LIDAR->command Jacobian uniformly and lost near-obstacle steering); a SELECTIVE Jacobian penalty would cut spurious open-space LIDAR sensitivity while sparing load-bearing near-obstacle sensitivity. URL: https://arxiv.org/abs/2207.13036

### Term 3: SELECTIVE augmentation / consistency (subset, not all)
- [SVEA, 2021] — applies augmentation SELECTIVELY (critic update only; actor sees only clean obs), showing "selective application of augmentation... improves generalization without destabilizing training." Precedent that WHERE you apply the consistency term matters and selective beats uniform. URL: https://www.nicklashansen.com/SVEA/
- [SADA, 2024] "A Recipe for Unbounded Data Augmentation in Visual RL" — extends SVEA to NON-photometric (geometric/structural) augmentations like our beam occlude/clear; selective-augmentation recipe for broader aug types. URL: https://arxiv.org/abs/2405.17416
- [SCPL, 2025] "Salience-Invariant Consistent Policy Learning" — consistency learning gated by SALIENCE (preserve task-relevant/salient features under augmentation). URL: https://arxiv.org/pdf/2502.08336

## Interpretation
Closes the last gap. The in-spec collision-competence lever exists and is well-precedented:
re-weight the FIXED V5 BC loss toward near-obstacle samples (Balanced-BC / DR-BC) — no
re-collection, directly attacks the collision wall B1 left untouched, and rebalances the same
goal-vs-obstacle imbalance B1's mechanism exposed (goal-following preserved, avoidance untouched).
Both gating axes for the asymmetric-penalty arm are precedented too: SELECTIVE Jacobian
regularization (J-SIGR) is the literal mechanism-level version of "cut spurious LIDAR gain in
open space, spare it near obstacles," and SELECTIVE/SALIENCE-gated augmentation-consistency
(SVEA/SADA/SCPL) is the where-to-apply-the-consistency-term precedent for the proximity gate.

## ENOUGH
Sufficient field context: all four B1 open questions now have named, in-spec precedents
(state-local/gated smoothness: L2C2/SPReD/GUIDE; selective consistency: SVEA/SADA/SCPL/J-SIGR;
fixed-dataset collision lever: Balanced-BC/DR-BC; oscillation-vs-reactivity: CAPS-temporal /
smooth-then-commit). Stopping at 3 iterations.
