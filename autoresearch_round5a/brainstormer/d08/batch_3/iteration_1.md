# Iteration 1 — Stream `d08`, Batch 3

## Prompt to kkanbu
> You are being consulted as the scientist/taste oracle to DESIGN the single experiment slot for stream `d08`, batch 3. `d08` is your paradigm-DISCOVERY stream (totally-new-idea, ANCHORLESS — anchor_reference = null; the bar is the card's own two-sided expected_falsification clause, not a paradigm anchor). Its job is to test paradigm hypotheses, and a valid outcome is a paradigm CONCLUSION as much as a win.
>
> Below is the full context package (summary_so_far.md), then the hard immutables block, then the decision I need and the output schema. I have not pre-decided anything — you choose the slot, including resolving the fork.
>
> ===== summary_so_far.md (verbatim) =====
> [full summary_so_far.md content passed verbatim — see summary_so_far.md in this directory; sections 1-6: websearch findings (PSE/Agarwal 2021, Peng 2026 sensitivity term, robomimic/Mandlekar 2021 rollout-selection), program.md §12.6/§12.8 conventions, within-stream cards d08-B1 (FALSIFIED, aux 34.22 vs no-aux 83.06) and d08-B2 (FALSIFIED, clearance-aux 51.67 vs no-aux 83.56; load-bearing mechanism = InfoNCE preserved WHAT clearance is but destroyed HOW it modulates the command; failure in input→action MAPPING not representation), cross-stream d07 DAgger champion ~92.43, no reopen candidates, and the fork to resolve.]
>
> ===== IMMUTABLES BLOCK (program.md §5 — your proposal MUST respect these; do not vary any) =====
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos (canonical v5_clean); no 10× scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> ===== THE DECISION + OUTPUT SCHEMA =====
> Propose ONE experiment for d08 batch 3 — a totally-new-idea / paradigm-discovery slot. First resolve the fork above (a third aux variant along thread ii, OR pivot to a different d08-flavored hypothesis because the aux-conditioning conclusion is reached). Then return: category / motivation / concrete config (paradigm/objective, network placement relative to frozen core, positive/negative or sensitivity construction, arms/controls, checkpoint-selection method that must NOT be a representation-axis metric, train δ=0.04 on canonical v5_clean) / expected outcome (metric, by how much vs no-aux ~83.5 and/or d07 ~92.43, why) / expected_falsification (two-sided: positive-gain AND mechanism-intact) / anchor_reference (null by construction — confirm).
> Single-seed feasibility acceptable. If no compelling proposal exists, say so explicitly and propose `skipped` with reason. If you need more context, say exactly what you need.

## kkanbu response
> I'm going to resolve the fork toward the third aux variant — but only because B2 changed the question, not because I'm clinging to the operator. Two batches falsified aux-conditioning, and I don't file that away neatly; the thing I keep returning to is that B2 gave me a *clean mechanistic diagnosis* I haven't yet acted on: InfoNCE preserved WHAT clearance is (RBF R² ~0.79) but destroyed HOW it modulates the command. The failure lived in the input→action mapping, not the representation. That is a precise, still-open question, and Peng 2026 names exactly the missing term — a pure invariance objective is silent on what should change, so you pair it with an explicit sensitivity objective. I'd be rationalizing a premature conclusion if I called 'aux is the wrong lever' before I've ever run the invariant-in-input-but-sensitive-in-mapping object. That's the honest test of my running thesis, not a repeat of the falsified thing.
>
> category: contrastive-aux / invariance-plus-sensitivity
>
> motivation: My whole program is finding the cheapest route to inducing an invariant competence by training objective rather than coverage — and B2 told me my objective was HALF-specified. It flattened the clearance→command gain because it only ever said 'be invariant,' never 'stay sensitive here.' So this isn't a third guess; it's the first time I actually build the object my thesis predicts should work. If the explicit sensitivity term rescues the braking reflex, that's real evidence for invariance-by-objective. If it doesn't — even with the mapping-side term added — THEN I've earned the paradigm conclusion that aux-conditioning is the wrong lever, and I'd own that as a genuine discovery finding.
>
> concrete config: Auxiliary contrastive head above the frozen core MLP (512,256,128 immutable; no gradients into locomotion), same LIDAR-only BC student setup as B1/B2, trained at δ=0.04 on canonical v5_clean. TWO paired objective terms: (1) INVARIANCE on nuisance far-density — positives = re-raycast copies perturbing ONLY obstacles outside the k-nearest set (the build-verified Δclearance=0 construction from B2, which I trust); (2) SENSITIVITY (the new term, per Peng 2026 / PSE) — explicitly push APART states whose near-field clearance-altering perturbation demands a different braking command, positives keyed on matched realized clearance→command response, negatives = states whose optimal braking differs. Arms: {no-aux baseline / invariance-only (= B2 clearance-preserving, the control that isolates the sensitivity term's contribution) / invariance+sensitivity (the hypothesis)} against the d07 DAgger direction as the honest fallback reference. Checkpoint selection: closed-loop rollout success on the six-density sweep, with the clearance→command Jacobian probe as the mechanism read — NEVER a representation-axis metric (B2's selector anti-selected on that [response truncated at max_tokens; completed in iteration 2])

## Status
- Slot covered: partial (response truncated at max_tokens mid-"concrete config")
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none — decision was made; completion needed only because of the token cap
