# Iteration 3 — Stream `d08`, Batch 2

## Prompt to kkanbu
Understood — I won't ask you to invent a precise pp magnitude (d08 uses the "CI excluding zero" convention, no fixed Δ). Two small commitments to close the proposal, both answerable from your own B2 thesis, not from stored numbers:
1. EXPECTED OUTCOME (directional, qualitative): under the clearance-preserving-positive operator, what do you expect to happen to (i) the six-density composite relative to the matched no-aux baseline and relative to B1's aux arm (which was -48.8 pp), (ii) WHERE the gain (if any) should be located across the density sweep, and (iii) the nearest-obstacle-dist probe R²? Just the direction and your reasoning — no invented numbers.
2. EXPECTED_FALSIFICATION: give me the single-sentence two-sided falsifier in the form "Hypothesis H about stream d08 is FALSIFIED if …", requiring BOTH (a) the OOD-dense composite must improve over the matched no-aux baseline (CI excluding zero) AND (b) the nearest-obstacle-dist probe R² must stay intact (≈ noaux 0.417, not collapsed toward B1's 0.018). Your wording.

## kkanbu response (verbatim)
1. Expected outcome, directionally. (i) On the composite I expect the clearance-preserving-positive operator to land at or above the matched no-aux baseline — the whole point of preserving clearance rather than overwriting it is that I'm not destroying the geometric signal the way B1's aux arm did when it crashed to -48.8 pp. B1 collapsed because the aux head decorrelated features from the very thing the actor needed at close range; this operator is designed to add an invariance-friendly representation *without* severing that. So relative to B1's aux arm I expect a large recovery; relative to no-aux I expect non-inferiority at minimum, with the real test being whether it edges above. (ii) If there's a genuine gain, it should sit in the OOD-dense bands — δ0.12/δ0.16 — not in the low-density open field. That's where the clearance information actually bites; at sparse densities the no-aux policy already has plenty of margin, so there's nothing for the operator to buy. This is the same logic I always lean on: the out-of-distribution densities are the real test of competence, and that's where a density-invariant clearance encoding should pay off if it pays off at all. (iii) The nearest-obstacle-dist probe R² should stay intact — close to the no-aux 0.417, NOT collapse toward B1's 0.018. That's the load-bearing claim: if 'clearance-preserving' means anything, the probe must still recover clearance from the representation. A collapsed R² would be the tell that I've reintroduced B1's failure mechanism under a new name.

2. Expected falsification: "Hypothesis H about stream d08 — that the clearance-preserving-positive operator induces a density-invariant representation that lifts OOD-dense performance WITHOUT destroying the clearance signal — is FALSIFIED if EITHER the OOD-dense composite fails to improve over the matched no-aux baseline (CI does not exclude zero) OR the nearest-obstacle-dist probe R² collapses away from the no-aux ≈0.417 toward B1's 0.018, since either failure means the operator bought no genuine invariance or it bought it by severing the very clearance information it was meant to preserve."

(graph-confidence 0.618 / llm-confidence 0.70, not flagged. session 81d02cfe-5ad8-45c3-a681-2d5e904e1ab5)

## Status
- Slot covered: yes — proposal COMPLETE (all 5 fields delivered across turns 1-3)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none

## Immutables self-check (run by brainstormer on the assembled config; all 8 positive evidence)
1. LIDAR only: positives are re-raycast LIDAR views (V5 75D = 2 base + 64 LIDAR + action hist); no depth/camera/RGB added — OK.
2. Locomotion frozen: BC student; aux projection head above the core; loco checkpoint read-only via absolute path (B1 convention, no gradients into it) — OK.
3. Env fundamentals fixed: physics / 30×30 m room / obstacle-generation logic unchanged. The far-obstacle perturbation is an OFFLINE re-raycast that produces a contrastive POSITIVE view; it does NOT alter the training env's obstacle-generation logic (env still spawns at δ=0.04) — OK.
4. Eval pipeline fixed: six-density sweep + fixed composite weighting; same unified eval path as B1 — OK.
5. Training-data scale fixed: v5_clean ~10k demos; clearance-preserving positives are derived/augmented FROM v5_clean (explicitly allowed); precomputed bank of K views is a finite augmentation set derived from the same scenes, NOT new demos and NOT a 10× scale-up — OK.
6. Core MLP (512,256,128) immutable: contrastive head is a separate projection on a param-free embedding tap (B1's return_embedding pattern; head dropped at save → checkpoint byte-structure unchanged) — OK.
7. Env = Go1NavigationForestEnvV5: yes — OK.
8. No curriculum: trains at FIXED δ=0.04 with NO density schedule across training steps; the k-nearest-preserving perturbation only changes FAR obstacles in the contrastive positive view, not the training-distribution timeline. Optimization schedules (LR cosine/warmup) are permitted non-curriculum — OK.
RESULT: all 8 clear → proposal accepted as-is (no §5 conflict to surface back to kkanbu).
