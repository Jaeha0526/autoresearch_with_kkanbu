# Websearch Report — Stream `d09`, Batch 2

**Stream**: d09 (totally-new, anchorless; `anchor_reference=null`, bar = card `expected_falsification`)
**Batch**: 2
**Total iterations**: 3
**Total WebSearch calls**: 9
**Total WebFetch calls**: 4
**Cap hit**: no (stopped at ENOUGH after iter 3 of max 5)

## Context recap
B1 (paired A/B, 3 seeds) tested a λ=1.0 density-invariance CONSISTENCY penalty on the BC
student. B−A=+1.98 pp composite, CI [-0.83,+4.06] SPANS 0 (favorable-but-inconclusive).
Weight-level mechanism: the penalty HALVED the LIDAR->command Jacobian (vyaw 2.20->1.07),
UNIFORMLY, sparing goal-following. It is a LIDAR-DESENSITIZER: the whole gain is open-space
oscillation-freeze removal (§13.6 yaw-flip) + a seed-variance collapse; obstacle-avoidance
competence gain ≈ 0 and collisions WORSE at δ=0.08 (10.3->14.0%). B2 directions (B1 part 7):
(1) PROXIMITY-GATED / asymmetric penalty (regularize open space only, preserve near-obstacle
LIDAR->yaw gain); (2) COMBINE the cheap stabilizer with a collision-TARGETING competence lever.

## Search trace

### Turn 1 — gated / state-local smoothness precedent
**Terms chosen** (and why): canonical action-smoothness regularizers (CAPS, our penalty is its
spatial-smoothness analog); whether smoothness can be made CONDITIONAL on state; Lipschitz-by-
region methods that smooth locally while keeping sensitivity. → [iteration_1.md](iteration_1.md)
- CAPS (Mysore 2021): spatial + temporal smoothness; our B1 penalty = a density-perturbation spatial-smoothness term. [cite: https://arxiv.org/abs/2012.06644]
- **SPReD (2025)**: smoothing CONDITIONAL on uncertainty — strength scales INVERSELY with uncertainty so critical states keep sensitivity; imitation-from-few-demos; reports reduced over-smoothing vs uniform. [cite: https://arxiv.org/pdf/2509.15981]
- **L2C2 (2022)**: LOCAL Lipschitz (per-transition neighborhood) keeps GLOBAL expressiveness; explicitly "OUTPERFORMED CAPS, which caused excessive smoothing and policy degradation." Direct theory for why our uniform penalty desensitized. [cite: https://arxiv.org/abs/2202.07152]
- Grad-CAPS (2024): expressiveness-preserving smoothness variant. [cite: https://arxiv.org/pdf/2407.04315]

### Turn 2 — collision-competence lever + oscillation-without-desensitization
**Terms chosen**: how to raise BC obstacle-avoidance (collision lever); remove decision-flip
without losing reactivity (temporal/hysteresis axis); precedent for additive smoothness+collision
IL losses. → [iteration_2.md](iteration_2.md)
- **SAFE-GIL (2024)**: improves BC collision avoidance by enriching data with near-obstacle recovery — BUT (fetch-verified) requires NEW data; CANNOT reweight a fixed set → out-of-spec under §5; must be adapted to a fixed-dataset reweighting. [cite: https://arxiv.org/pdf/2404.05249]
- "Irrational Machine" (2026): names our failure ("route flips because the policy itself changes"); prescribes SMOOTH-THEN-COMMIT (EMA + hysteresis + dwell-time). Test-time controller → eval immutable; in-spec analog = a TEMPORAL-consistency training penalty (CAPS temporal term). [cite: https://arxiv.org/pdf/2510.10823]
- NovaDrive (2025): additive IL loss = imitation + smoothness + COLLISION penalty (combine-arm precedent). [cite: https://arxiv.org/pdf/2507.23042]
- CIMRL (2024): handles conflicting imitation-vs-safety objectives (interference check for the combine-arm). [cite: https://arxiv.org/html/2406.08878v2]

### Turn 3 — fixed-dataset competence lever + selective-Jacobian / selective-consistency
**Terms chosen**: a fixed-dataset near-obstacle BC reweighting (replace SAFE-GIL under §5);
SELECTIVE Jacobian/input-gradient regularization (mechanism-matched to B1's Jacobian finding);
SELECTIVE augmentation-consistency (subset, not all states). → [iteration_3.md](iteration_3.md)
- **Balanced-BC (2025)**: IN-SPEC fixed-dataset lever — re-weight near-obstacle ("object-interaction") states UP in the BC loss; names the goal-dominates-obstacle imbalance exactly. No re-collection. [cite: https://arxiv.org/pdf/2508.06319]
- DR-BC (2025): density-ratio BC-loss reweighting on a fixed dataset. [cite: https://arxiv.org/abs/2510.01479]
- **J-SIGR (2022)**: SELECTIVE input-gradient / Jacobian-norm regularization (regularize where saliency is spurious) — literal "cut spurious open-space LIDAR gain, spare near-obstacle gain." [cite: https://arxiv.org/abs/2207.13036]
- SVEA (2021) / SADA (2024): SELECTIVE augmentation beats uniform; SADA extends to geometric augs like our beam occlude/clear. [cite: https://www.nicklashansen.com/SVEA/ , https://arxiv.org/abs/2405.17416]
- SCPL (2025): salience-GATED consistency learning. [cite: https://arxiv.org/pdf/2502.08336]

## Citations summary
- [Mysore et al. 2021] CAPS "Regularizing Action Policies for Smooth Control with RL" — https://arxiv.org/abs/2012.06644 — iter 1, iter 2
- [Grad-CAPS 2024] "Gradient-based Regularization for Action Smoothness" — https://arxiv.org/pdf/2407.04315 — iter 1
- [2026] "Enhancing Control Policy Smoothness by Aligning Actions w/ Preceding-State Predictions" — https://arxiv.org/html/2601.18479 — iter 1
- [SPReD 2025] "Uncertainty-Based Smooth Policy Regularisation" — https://arxiv.org/pdf/2509.15981 — iter 1
- [Shen et al. 2020] SR2L "Deep RL with Robust and Smooth Policy" — http://proceedings.mlr.press/v119/shen20b/shen20b.pdf — iter 1
- [L2C2 2022] "Locally Lipschitz Continuous Constraint for Stable & Smooth RL" — https://arxiv.org/abs/2202.07152 — iter 1
- [2025] "Safety-Critical Control via Filtered CBFs" — https://arxiv.org/abs/2503.23267 — iter 1
- [SAFE-GIL 2024] "SAFEty Guided Imitation Learning" — https://arxiv.org/pdf/2404.05249 — iter 2
- [GUIDE/TSUM 2025] "Robot Navigation w/ Task-Specific Uncertainty Management" — https://arxiv.org/html/2505.13837v1 — iter 2 (fetched)
- [2026] "The Irrational Machine" (smooth-then-commit / hysteresis) — https://arxiv.org/pdf/2510.10823 — iter 2
- [NovaDrive 2025] "Goal-Based Vision-Language Driving" — https://arxiv.org/pdf/2507.23042 — iter 2
- [CIMRL 2024] "Combining IMitation and RL for Safe Driving" — https://arxiv.org/html/2406.08878v2 — iter 2
- [Balanced-BC 2025] "Towards Balanced Behavior Cloning from Imbalanced Datasets" — https://arxiv.org/pdf/2508.06319 — iter 3
- [DR-BC 2025] "Density-Ratio Weighted Behavioral Cloning" — https://arxiv.org/abs/2510.01479 — iter 3
- [Long-tail 2025] "Data-Centric Criticality Metrics for Robust Offline RL" — https://arxiv.org/html/2508.18397v2 — iter 2
- [J-SIGR 2022] "Jacobian Norm with Selective Input Gradient Regularization" — https://arxiv.org/abs/2207.13036 — iter 3
- [SVEA 2021] — https://www.nicklashansen.com/SVEA/ — iter 3
- [SADA 2024] "Recipe for Unbounded Data Augmentation in Visual RL" — https://arxiv.org/abs/2405.17416 — iter 3
- [SCPL 2025] "Salience-Invariant Consistent Policy Learning" — https://arxiv.org/pdf/2502.08336 — iter 3

## Dead ends
- Sliding-mode-control "chattering suppression" results (term 2, iter 2) → classical SMC, not learned-policy oscillation; not actionable here.
- CBF / Filtered-CBF safety filters (iter 1) → test-time safety-filter controllers; d09 eval pipeline is immutable, so not directly usable (conceptual only).

## For the brainstormer
- **The B2 proximity-gated penalty has strong, named precedent and a clear theory of why B1's uniform version failed.** L2C2 shows GLOBAL/uniform smoothness over-smooths and degrades competence (it explicitly beat CAPS by going state-LOCAL); SPReD and GUIDE/TSUM show CONDITIONAL smoothing — light where it matters ("precise near obstacles, less critical in open space" is GUIDE's literal motivation), strong elsewhere. Our obstacle-proximity gate is a simpler, geometric instance of this established principle. This de-risks the gated arm.
- **For the asymmetric penalty, two design templates exist**: (a) gate the WHERE — apply the consistency/augmentation term only to open-space samples (SVEA/SADA/SCPL: selective augmentation beats uniform; SADA covers geometric augs like beam occlude/clear); (b) gate the WHAT — a SELECTIVE Jacobian / input-gradient penalty (J-SIGR) that cuts spurious LIDAR sensitivity while sparing load-bearing near-obstacle sensitivity, matching B1's Jacobian-gain mechanism at the weight level.
- **The collision-competence lever should be a FIXED-DATASET BC reweighting, NOT data re-collection.** SAFE-GIL (the obvious collision lever) requires new demos → forbidden by §5 (canonical V5 demos, no re-collection). The in-spec replacement is Balanced-BC / DR-BC: upweight near-obstacle ("object-interaction") samples in the BC loss. Bonus: Balanced-BC names B1's exact pathology (goal-reaching dominates, obstacle-avoidance underrepresented → goal-following preserved while avoidance untouched), so this directly attacks the collision wall B1 left intact.
- **The combine-arm is standard and trainable**: additive (BC + smoothness + collision) IL losses are common (NovaDrive); the freeze-vs-collide split is the same imitation-vs-safety disjoint-objective structure others handle (CIMRL) — watch for interference, but precedent says additive is the default.
- **Oscillation axis caveat**: the literature's anti-oscillation fix is "smooth-then-commit" (hysteresis/dwell-time) which is TEST-TIME (eval immutable here). The in-spec analog is a TEMPORAL-consistency TRAINING penalty (CAPS temporal term) — note B1 used only the SPATIAL form, so a temporal variant is an untried, in-spec lever for the same freeze failure.
- **Reporting reminder carried from B1 part 7**: the stabilizer may CAP tail upside (control A's best seed beat every B seed). Whatever B2 arm is chosen, report best-seed alongside mean and check whether the gating/competence lever restores the high-competence tail.
