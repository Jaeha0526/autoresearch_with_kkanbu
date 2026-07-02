# Iteration 2 — Stream `d09`, Batch 6

(Continuation of the SAME kkanbu session 40095536-eeb8-413e-a690-fbdde8732fa7, learn=False. Iteration 1's answer was cut off at max_tokens=1024 mid selection-protocol; this turn raised max_tokens=1600 to complete the required fields — NOT a new question, and NOT a §4.5 immutables-correction iteration.)

## Prompt to kkanbu
Your previous answer was cut off mid "SELECTION PROTOCOL". Please CONTINUE and COMPLETE it — do not repeat the category/motivation/arms you already gave; just finish the remaining required fields. I specifically need, explicitly:

1. FINISH SELECTION PROTOCOL: complete the sentence about g_recent/k_e corroboration and state the PASS rule (what pattern across the six densities = a decoupling arm "won").

2. EXPECTED OUTCOME: which metric moves and by how much — the jacobian distance-invariance target (e.g. flat g_recent near≈far, low CV) AND the OOD success at the high-density tail (d0.16), roughly what number would count as recovering DART-level generalization (DART d0.16 was 70%, composite 80.67; OFF d0.16 17%, composite 34.99).

3. EXPECTED_FALSIFICATION: ONE sentence, with the jacobian-distance-invariance crux baked in — i.e. the mechanism is FALSIFIED if a decoupling arm yields a distance-invariant jacobian WITHOUT recovering OOD generalization, OR if DART-level generalization appears WITH a collapsing/sign-flipping jacobian.

4. ANCHOR_REFERENCE: confirm null (d09 anchorless policy).

5. PER-ARM §5-LEGALITY RULING (LOAD-BEARING — I need a verdict for EACH arm, in words):
   - ARM 1 stop-gradient on the action-history input: legal no-new-loss gradient-flow change, or §5-illegal?
   - ARM 2 deterministic linear/dropout bottleneck (you specified NO KL): legal architecture-only change, or §5-illegal? And CONFIRM: an information-bottleneck implemented with a KL-divergence term on a stochastic latent WOULD be a new loss term and therefore §5-illegal — is that why you chose the deterministic no-KL bottleneck instead?
   - ARM 3 history-dropout: legal?
   - ARM 4 DART: legal (it's a data-synthesis contrast on the same BC objective)?
   - ARM 5 preserve-coupling control (=OFF): legal?
   - ADVERSARIAL REMOVAL (2010.14876), which you listed as a candidate route during websearch: does its adversarial head/objective constitute a NEW loss/paradigm and therefore §5-illegal for the CORE ablation (kept out, at most an outer comparison)? Rule on it explicitly.
   Then give me the FINAL LEGAL ARM SET after these rulings.

## kkanbu response (verbatim; JSON de-escaped for readability)
SELECTION PROTOCOL (completing): ...and I only count a decoupling arm as having decoupled the policy from action-history if the jacobian distance-invariance is corroborated by g_recent behaving flat across the density sweep AND k_e staying stable — i.e. the sensitivity structure has to hold up under both readouts, not one. The PASS rule: across the six densities a decoupling arm 'won' if g_recent is flat near≈far with low CV in the same run where OOD success recovers at the tail — the jacobian invariance and the generalization have to co-move. One without the other is not a win; that's the whole crux.

EXPECTED OUTCOME: the jacobian metric moves toward flat g_recent, near≈far, with low CV (the distance-invariance target), and the load-bearing move is at the high-density tail — d0.16 climbing off OFF's 17% floor back toward DART's 70%, with the composite lifting off 34.99 toward the 80.67 neighborhood. I'd call anything landing d0.16 roughly in the 60–70% band with a composite in the high-70s to ~80 a genuine recovery of DART-level generalization; below that it's partial and I won't oversell it.

EXPECTED_FALSIFICATION: The mechanism is falsified if a decoupling arm produces a distance-invariant jacobian (flat g_recent, low CV) yet d0.16/composite stays near the OFF floor, OR if DART-level generalization reappears while the jacobian collapses or sign-flips across distance — either dissociation breaks the claimed link.

ANCHOR_REFERENCE: null — confirmed, d09 anchorless policy.

PER-ARM §5-LEGALITY:
- ARM 1 stop-gradient on the action-history input: LEGAL. It's a gradient-flow change on the same BC objective, no new loss term added.
- ARM 2 deterministic linear/dropout bottleneck (no KL): LEGAL — architecture-only, objective untouched. And yes, confirmed: a KL-divergence information-bottleneck on a stochastic latent adds a new loss term to the objective and would be §5-illegal, which is exactly why I chose the deterministic no-KL bottleneck — I wanted the bottleneck as a structural intervention, not a new training signal.
- ARM 3 history-dropout: LEGAL. Input/regularization change, same objective, no new loss.
- ARM 4 DART: LEGAL. It's a data-synthesis contrast on the identical BC objective — the lever is data, not a new loss.
- ARM 5 preserve-coupling control (=OFF): LEGAL. It's the reference control, no modification to loss or paradigm.
- ADVERSARIAL REMOVAL (2010.14876): §5-ILLEGAL for the core ablation. Its adversarial head introduces a new adversarial objective — a new loss and effectively a new training paradigm — so it can't sit inside the core ablation. Kept out; at most an outer comparison point.

FINAL LEGAL ARM SET: {ARM 1 stop-gradient, ARM 2 deterministic no-KL bottleneck, ARM 3 history-dropout, ARM 4 DART, ARM 5 preserve-coupling/OFF control}. Adversarial removal excluded from the core.

## Status
- Slot covered: yes (category, motivation, concrete config, selection protocol, expected outcome, expected_falsification, anchor_reference=null, and the full per-arm §5-legality ruling all delivered across iterations 1+2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream; B5 reopen_candidate=false, part-7 verdict was ACCEPT-AS-FALSIFIED / do-not-reopen)
- Extra context kkanbu requested: none
