# Iteration 2 — Stream `d06`, Batch 2

## Search rationale
Two remaining gaps after iteration 1: (a) the FREE lever -- best-checkpoint
selection in PPO, to fix the seed_1 over-training outlier (eval'd 355M steps past
its reward peak); and (b) whether adding a speed/collision penalty (braking) keeps
or erodes the density-invariant perception OOD win, and how cautious-policy reward
weight interacts with dense-clutter generalization. Searched checkpoint selection,
PPO late-training collapse/decline, and speed-dependent penalty x OOD generalization.

## Search terms used
1. "best checkpoint selection PPO reinforcement learning evaluation reward peak early stopping overtraining policy degradation"
2. "PPO policy performance collapse late training return decline checkpoint selection generalization gap"
3. "speed-dependent collision penalty reinforcement learning generalization out-of-distribution dense obstacle density cautious policy transfer"

## Findings

### Term 1: best-checkpoint selection in PPO
- Field consensus (multiple results): two protocols -- (i) EARLY STOPPING with patience T (halt when no val-metric improvement for T consecutive evals, retain best-so-far); (ii) POST-HOC selection (train fixed budget, pick the checkpoint with best held-out/eval score). For d06 (training already done), post-hoc best-by-return is the zero-retrain fix.
- [arXiv 2511.09864] "Uncertainty-Guided Checkpoint Selection (UGCS) for RL Finetuning" — checkpoint selection is critical under high training variance; pick by an uncertainty/aggregated-reward criterion rather than the final step. URL: https://arxiv.org/pdf/2511.09864
- WARNING (relevant): "aggregated TRAIN rewards can be MISLEADING in non-stationary environments" -- so prefer best-by-EVAL-RETURN if available; train-reward-peak (what d06's logs have: s1 146M / s2 251M / s3 439M) is a cheap proxy but verify against eval. URL (early-stopping primer): https://machinelearningmastery.com/early-stopping-to-avoid-overtraining-neural-network-models/

### Term 2: PPO late-training decline / collapse
- [arXiv 2503.01491] "What's Behind PPO's Collapse... Value Optimization Holds the Secret" — late-training policy degradation is tied to value/critic mis-estimation; mitigations include early stopping and small LR. URL: https://arxiv.org/html/2503.01491v1
- General: "Plateaus where performance stagnates are common in on-policy RL like PPO -- sample-based loss estimates become poor proxies for the true objective late in training" -> confirms d06's seed_1 reward decline (259.7@146M -> 236.2@501M) is an expected PPO failure mode, not a bug; the fix is checkpoint selection / early stop, not retrain. URL: https://apxml.com/courses/.../troubleshooting-ppo-instability
- [arXiv 2511.20718] ST-PPO — claims "competitive peak performance and robust convergence WITHOUT requiring early stopping or careful checkpoint selection" (a training-side alternative; heavier than a checkpoint pick). URL: https://arxiv.org/html/2511.20718v1

### Term 3: speed/collision penalty x OOD generalization (composition + over-conservatism risk)
- [arXiv 2603.09460] "SEA-Nav: Safe and Agile Quadruped Navigation in Cluttered Environments" — directly the d06 fast-vs-safe tension on a quadruped; project page https://11chens.github.io/sea-nav/ (PDF text not extractable). URL: https://arxiv.org/pdf/2603.09460
- KEY NUANCE / RISK (multiple): "in densely cluttered environments, commonly used collision+reaching rewards are HARD TO BALANCE -- dense obstacles bring EXCESSIVE collision penalties causing CONSERVATIVE (over-slow) movement." -> a too-strong braking penalty risks over-conservatism that could erode the densest-cell win. Penalty MUST be calibrated.
- COUNTER-SIGNAL (autonomous racing, arXiv 2604.16702 / 2604.09499): REMOVING explicit collision penalties (truncating value horizon + episode termination instead) improved OOD generalization and hardware transfer -- "maximize velocity, avoid OVERFITTING on collision avoidance, parameterize spatial reasoning for OOD." Argues a heavy collision/braking penalty can HURT OOD; a light, velocity-coupled term is safer than a large flat one. URLs: https://arxiv.org/html/2604.16702 , https://arxiv.org/html/2604.09499v1
- [Preprints 2025 maritime] confirms the monotone speed-clearance dial: higher avoidance weight -> larger clearance + more cautious policy. URL: https://www.preprints.org/manuscript/202510.2185

## Interpretation (1-3 sentences)
The free lever (a) is well-grounded: d06's seed_1 decline is a textbook PPO
late-training plateau/degradation, and post-hoc best-by-eval-return (or train-reward-
peak as a cheap proxy, verified against eval) is the standard zero-retrain fix --
but anchor-comparability (privileged_rl's checkpoint protocol) must be checked first.
For lever (b), the field gives a clear CALIBRATION warning: a velocity-coupled /
clearance-margin penalty is the right small, curriculum-free knob, but an over-large
collision penalty causes over-conservatism and can erode OOD -- so the brainstormer
should add a LIGHT velocity-dependent term, not a big flat collision-weight bump.

## Stopping decision: ENOUGH
Both batch-2 levers now have actionable field grounding -- (a) post-hoc best-by-
return checkpoint selection (standard PPO fix for the seed_1 late-training decline);
(b) a light, velocity-/clearance-coupled collision penalty as the curriculum-free
braking knob, with an explicit over-conservatism/OOD-erosion calibration caveat.
Further searches would be diminishing returns; the brainstormer can design from here.
