# Summary So Far — Stream `d09`, Batch 5

Stream d09 is a paradigm-DISCOVERY stream (anchorless: `state/anchors/d09.json` does not
exist; per ADR-0009 §2e verdicts are judged vs the card's pre-registered
`expected_falsification` clause, not a composite Δ-to-anchor). The d09 thesis across
batches: the LIDAR-Attention + 3-step-action-history velocity BC student fails on the
δ0.16 OOD tail because its high-gain committed-avoidance circuit FREE-RUNS in the
open/near-empty regime (>1.5–3m clearance) the v5_clean demos never anchored. The
running OFF baseline (no value head, no shaping, v5_clean) composite ≈ **78.72**
(weighted, 6-density 1/1/1/1.5/2/2.5, denom 9.0), ~60% @ δ0.16.

## Current state relevant to this stream (from d09-B4 card, parts 5/6/7)

d09-B4 tested **DART optimized-noise augmentation**: relabel action-history-perturbed
states in the >1.5m-clearance band with the supervisor's corrective action (intent: teach
yaw-history-invariance), sub-1.5m left unsynthesized as a falsifier. **DECISIVELY
FALSIFIED — augmentation NET HARMFUL**: OFF=78.72 ≫ ON(DART)=55.33 ≫ ABL(shuffled)=27.00
(single-seed, §4.4 falsification exception). ON was below OFF at EVERY density.

**Mechanism (B4 part 6, well-supported via matched-state Jacobian probes):** DART's
synthesis DAMAGED the controller's yaw damping. The yaw policy's history-dependence WAS
its temporal damping/low-pass. The errors-in-variables relabel STRIPPED it (g_recent
yaw-momentum 0.496→0.073, ~7× lower) while goal-gain rose (k_e 0.081→0.237) → a
LOW-DAMPING HIGH-GAIN reactive controller that dithers in open low-density space (|vyaw|
0.66 vs OFF 0.11) → 48% timeout @ δ0.01 (an inverted-U in density), converting to
collisions at high density. Two confounds REJECTED: (a) no underdamped limit-cycle
(eigenvalues real, frac_complex 0.000); (b) early-stop confound rejected (OFF@180k val
2.53e-4 beats ON's best floor 4.50e-4 with healthy high-damping gains). Harm is INTRINSIC
to the augmentation. The relabel also only DILUTED the history→action correlation to
**0.685** (intended 0; base 0.9965) — the injected σ_vyaw 0.26 ≈ base hist-vyaw std 0.28,
so the synth rows were a noisy errors-in-variables regression target, not a clean
invariance target (raised BC val floor 1.9×, forced early-stop at 180k).

## B4 part-7 forward direction (the B5 thesis)

Open question, now sharp: **is open-regime (>1.5m) coverage actually the lever, once
delivered WITHOUT damaging the controller's temporal damping AND WITHOUT diluting the
invariance target?** Proposed B5 single axis = the **SYNTHESIS OPERATOR**, holding the
>1.5m coverage volume and the sub-1.5m-unsynthesized falsifier FIXED:
- Replace action-history-perturbation+dilute-relabel with a **history-PRESERVING
  state-displacement**: place the STATE off-manifold in the open band (geometry/position
  drift) while leaving the action-history channel intact, so the supervisor demonstrates
  committing-from-drift WITH its native damping preserved.
- A **CLEAN relabel** that drives the history→action correlation GENUINELY to 0 (not a
  σ≈base-std noisy errors-in-variables target).
- Add a **MECHANISM GATE** (matched_state_gain_vs_manifold_distance.py): g_recent / k_e
  must stay near OFF's healthy high-damping values — a composite lift does NOT count if
  bought by re-damaging the damping.

## Relevant prior websearch (batch_4 report.md, "For the brainstormer")

- Committed direction was: attack OOD COVERAGE via a DERIVED dataset, not the safety
  objective (B3 closed in-training value-gradient shaping as structurally unsafe). Two
  legal routes flagged: (1) DART optimized-noise demo synthesis [Laskey 2017] — the route
  B4 took and that FAILED; (2) DADAgger-style OOD-targeted relabeling [2301.01348].
- Stable-BC [Wang & Losey 2025] surfaced as a covariate-shift-control BC variant (relevant
  to "stability-preserving" augmentation).
- B5 fallback HELD (do not design now): inference-time CBF / latent-policy-barrier filter
  [2511.18606, 2508.05941, 2003.08028] — caveat: learned filters inherit the OOD-coverage
  hole.
- Distinctness guard: TAR contrastive representation [2503.20839] drifts into d08's
  encoder territory — keep d09 framed as DATA-COVERAGE anchoring of the BC trunk.

## Known open questions for THIS batch (B5 search target)

1. Data-augmentation / synthetic-relabel methods for IL/BC that **PRESERVE temporal /
   recurrent structure or controller damping** (vs the DAgger/DART family that injects
   action/state noise and can strip the very temporal structure that stabilizes control).
2. **Clean counterfactual relabeling** achieving TRUE invariance without an
   errors-in-variables (noisy-input-still-correlated-label) target.
3. **Coverage-vs-stability tradeoffs** in offline/IL navigation: expand STATE coverage
   without destabilizing the learned controller (history-preserving state displacement).
4. **Mechanism-gated / behavior-constrained augmentation**: accept a coverage lift only if
   a behavioral/gain invariant is preserved.
