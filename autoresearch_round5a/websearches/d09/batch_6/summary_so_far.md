# Summary so far — Stream `d09`, Batch 6

Stream `d09` is an anchorless paradigm-discovery line (`anchor_reference=null`;
falsification-clause path per ADR 0009 — there is NO `composite_weighted` anchor
to benchmark against; verdicts rest on pre-registered absolute bars + a mechanism
gate). The field-champion frontier for context is `d07-B3 = 92.43` composite
(cited in `experiment_cards/d09/batch_5/B5.json` part 5); every d09 arm to date
sits well below it.

## Current state relevant to this stream (from d09 cards, chiefly batch_5/B5.json parts 5-7)

d09 has evolved from a "coverage-magnitude" chase into a mechanism-discovery line.
The load-bearing result of the just-terminal `d09-B5` (single-axis synthesis-operator
swap; single-seed):

- Composites: OFF (v5_clean no-aug) = 34.99  |  ON (novel history-preserving
  commit-to-manifold) = 62.28  |  DART (B4 re-run contrast) = 80.67 (best arm).
- **Every failure across every arm/density is a COLLISION** (timeout=0%, fall=0%);
  the card's predicted open-space "dither/timeout" mode never appeared.
- The novel ON arm was FALSIFIED against its pre-registered absolute bar
  (d0.16 = 41% vs the 65% bar; ON < DART at every density).

**Dominant failure mechanism (B5 parts 6-7, verbatim synthesis):** the pre-registered
mechanism gate's `g_recent` signal (`matched_state_gain_vs_manifold_distance.py`,
partial 2:74) is NOT "native yaw damping" as the card theorized — it is the **k=3
action-history self-echo COPYCAT coupling**. Findings:
- OFF (worst) has the LOWEST BC val-loss (0.000247), LATEST best_step (554k), trained
  the full 600k with NO early-stop — yet scores worst. Classic BC copycat / covariate-shift
  signature: val-loss selection walked OFF into the DEEPEST-copycat checkpoint. Its jacobian
  `g_recent` is high near-manifold but COLLAPSES / SIGN-FLIPS far-OOD (manifold-parasitic).
- DART (best) wins by STRUCTURALLY perturbing the action-history channel → SHEDS the
  copycat crutch → a **distance-INVARIANT jacobian** (flat near AND far OOD).
- ON failed because it was designed to PRESERVE `g_recent` (the copycat coupling), papering
  over it with an on-manifold-only goal gain (`k_e` inflated ~7.5x) that decalibrates off-support.
- **The real discriminator of the winner is jacobian DISTANCE-INVARIANCE across OOD
  densities, NOT composite score or gain magnitude/sign.** (kkanbu explicitly withheld
  promoting this to "THE criterion" — 6 distance bins is thin; needs seed + second-OOD-axis
  replication.)

## kkanbu's committed d09-B6 direction (B5 part 7, verbatim intent)

Keep the vehicle, pivot the framing: test the copycat coupling DIRECTLY. **A direct
action-history DECOUPLING ablation** — instead of DART's stochastic perturbation,
sever/bottleneck the `g_recent` channel at TRAINING time (e.g. stop-gradient /
information-bottleneck on the action-history input) so the policy structurally cannot
lean on the self-echo. Arms: the decoupling intervention vs DART (shed-via-perturbation)
vs a preserve-coupling control. **SELECT ON jacobian distance-invariance across OOD
densities, not the composite** (the score is downstream). Falsifiable prediction: any
intervention that drives jacobian distance-invariance recovers DART-level or better OOD
generalization; any intervention that preserves `g_recent` shows the jacobian collapse/invert
OOD regardless of in-distribution score.

## Relevant prior websearch findings (websearches/d09/batch_5/report.md)

Batch-5 grounded the coverage/reverse-dynamics vehicle (SRA 2406.12550 built on ROMI;
diffusion restore-to-clean 2510.14467; DART 2017; GuDA 2310.18247 constrained-at-generation
≠ gated; Dissipative IL 2210.00979 as damping-preservation ancestor). Those results are
about the SYNTHESIS OPERATOR and are now largely superseded by B5's mechanistic pivot:
the lever is not coverage volume but SHEDDING the action-history copycat coupling. The
batch-5 "measure, don't assume, decorrelation" lesson carries forward.

## Known open questions for batch-6's topic (action-history decoupling)

1. What is the established literature on the **action-history / observation-history "copycat
   problem" and causal confusion in behavioral cloning** (Wen et al.), and what remedies exist?
2. Do **stop-gradient / information-bottleneck** interventions on a history channel provably
   break the self-echo shortcut without destroying the useful temporal signal, and how are they
   implemented in BC?
3. Is **jacobian distance-invariance / OOD-invariance** an established policy-selection criterion,
   or is d09 proposing something novel? (Promoted tool `tools/manifold_distance_invariance_summary.py`
   scores this; `matched_state_gain_vs_manifold_distance.py` produced the B5 gate.)
4. How to design the **preserve-coupling control** arm so the contrast isolates the decoupling axis.
