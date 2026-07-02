# Iteration 1 — Stream `pil_control`, Batch 2

## Prompt to kkanbu
(Full context packed: summary_so_far.md verbatim + program.md §5 immutables block verbatim + the pil_control-tailored B2 question asking for category / motivation / concrete config / expected outcome / expected_falsification, single-axis off the frozen B0 recipe. Verbatim prompt:)

> You are designing experiment slot B2 for the `pil_control` stream (Behavior Cloning → 3D velocity)... [full summary_so_far §1-6 verbatim], [IMMUTABLES block: 1. Perception LIDAR only; 2. Locomotion frozen; 3. Environment fundamentals fixed; 4. Evaluation pipeline fixed (six-density sweep, fixed composite weighting); 5. Training-data scale fixed ~10k; 6. Core MLP (512,256,128) immutable; 7. Env = Go1NavigationForestEnvV5; 8. No curriculum — training δ=0.04 fixed across steps, optimization schedules permitted], QUESTION: Propose ONE experiment in PIL-Control for slot B2, hit a specific mechanism, 1+2 seed staging, change ONE thing relative to the frozen B0 recipe (single-axis). Return category / motivation / concrete config / expected outcome / expected_falsification (mechanism-level two-sided). If you need more context say what; if no compelling proposal say `skipped` with reason.

(Session dfb9459b-8ae5-4860-8dc2-ddf3d962b378, learn=False, profile=scientist.)

## kkanbu response (verbatim — TRUNCATED at max_tokens; expected outcome + expected_falsification completed in iteration_2)
> category: data-side label-synthesis (CCIL corrective-recovery augmentation, gated to continuous regions).
>
> motivation: B1 gave me a clean, mechanistically-understood negative — DART's σ was an order of magnitude below the contact-band width, so input-noise could only reshape the data-dense mid-range and actually FLATTENED the sparse contact Jacobian. That told me δ0.16 isn't a wrong-σ coverage problem I can fix by jittering inputs; it's a missing-label problem. The vy≡0 expert never demonstrated recovery, and the websearch consensus is unambiguous: BC has no intrinsic recovery mechanism, it must be SUPPLIED. So the honest next move is to stop trying to amplify behavior that isn't in the data and instead SYNTHESIZE the corrective labels the demonstrator never produced — which is exactly the open demonstrator-vs-method question I named in B1 part-7. CCIL lets me do that inside fixed-dataset BC and the immutable core MLP, no interactive expert, no new data, no 10× scale-up. It's the cheapest route that could actually induce the recovery competence rather than just covering more of what's already there.
>
> concrete config: ONE axis changes vs B0 — the dataset. Everything else frozen at the B0 recipe (algorithm=bc, core MLP [512,256,128], lr 1e-3 cosine, batch 1024, warmup 1000, min_lr_ratio 0.01, patience 20, early-stop on, restore=null, action_history_len=0 / 66D). Step 1: fit a locally-Lipschitz forward dynamics model f(obs, vel)->obs' on v5_clean (small MLP, spectral-norm or Lipschitz penalty to enforce the smoothness CCIL requires; this auxiliary model never touches the policy gradients or the core). Step 2: for each demo state, sample perturbed neighbor states OFF the demo manifold and use the dynamics model to compute the corrective velocity label that drives the neighbor back toward the demo distribution — append these (synthetic_obs, corrective_vel) pairs to the training set. CRITICAL guardrail to honor the continuity tension: GATE label synthesis to continuous LIDAR regions only — gate on per-beam clearance gradient / local Lipschitz-residual of the fitted model, and REFUSE to synthesize labels where the model's prediction residual exceeds a threshold at the contact band (clearance jumps discontinuously there, exactly where smoothness breaks). I'd rather supply fewer, valid recovery labels in the continuous neighborhood than manufacture garbage across the discontinuity. Hold synthesized-fraction modest (pilot it — there's no literature constant) so I don't drown the real demos.
>
> expected outcome: δ0.16 should move — that's the cell B1 couldn't touch (60.7 vs 62 anchor). If the synthesized corrective labels genuinely supply contact-regime recovery, I exp[TRUNCATED — completed in iteration_2]

## Status
- Slot covered: partial (proposal + motivation + concrete config complete; expected outcome + expected_falsification truncated at token cap)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
