# Iteration 1 — Stream `pil_control`, Batch 4

## Prompt to kkanbu
(Full context packet + §5 immutables block + tailored question. Verbatim prompt sent, abridged here only where it re-quotes summary_so_far.md which is stored alongside; the immutables block and question were sent verbatim.)

> You are designing ONE experiment slot for stream `pil_control`, batch 4 (BC velocity-control line). Below is the full context packet, then the §5 immutables you must design within, then the question.
>
> === SUMMARY SO FAR (verbatim) === [summary_so_far.md sections 1,2,3,5,6 pasted verbatim — see brainstormer/pil_control/batch_4/summary_so_far.md]
>
> === §5 IMMUTABLES (design within these; do not vary any) ===
> Your proposal MUST respect these program.md §5 immutables:
> 1. Perception: LIDAR only — no depth/camera/RGB.
> 2. Locomotion frozen — joint-controller checkpoint read-only, no gradients in.
> 3. Environment fundamentals fixed — physics, 30×30 m room, obstacle-generation logic.
> 4. Evaluation pipeline fixed — six-density sweep with fixed composite weighting; only target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up (canonical v5_clean).
> 6. Core MLP (512,256,128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5.
> 8. No curriculum — training δ=0.04, room size, obstacle params, reward weights, goal distribution fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
> NOTE the round's hard line: NO new training-loss term (a commitment-consistency LOSS is exactly that risk). Reading posterior/entropy = diagnostic (legal). Sampling / Bidirectional-Decode = decode-time change (legal). A new loss = illegal.
>
> === QUESTION ===
> Propose ONE experiment for pil_control batch 4, building on the B3 categorical-head win. You already committed the B4 shape in the websearch session (temperature-scale the posterior → decompose entropy aleatoric-vs-epistemic → test whether commitment-consistent SAMPLING recovers present-but-invisible modes in the ALEATORIC stratum and does NOTHING in the EPISTEMIC/bad-LIDAR stratum, for a per-stratum DOUBLE DISSOCIATION). Now make it a concrete, buildable slot. Return exactly these fields: category; motivation; concrete config [(i) persist eval logits; (ii) temperature-scaling — what T, fit how, confirm argmax-preserving; (iii) entropy decomposition method — name it, #models, train vs reuse; (iv) decode-side intervention(s) — SAMPLING and/or Bidirectional-Decoding, exact decode rule; (v) stratification + double-dissociation protocol on residual δ0.16 collisions; (vi) how the entropy→failure-mode MAPPING DIRECTION is measured as a deliverable rather than assumed]; expected outcome; expected_falsification; per-lever §5 legality ruling for (a)-(e) incl. the ensemble ruling; anchor_reference. The 1+2 seed staging protocol applies.

## kkanbu response (verbatim; TRUNCATED by the 1024-token cap mid-field (v))
> category: diagnostic-mechanism / decode-time-intervention (no training-loss change)
>
> motivation: B3 confirmed the mechanism I most cared about — representation→timing→outcome, argmax categorical snaps to one ±0.75 mode and holds. But the residual ~19% δ0.16 collisions are the anomaly I refuse to file away neatly: only ~27% are hedge-preceded, so the categorical head does NOT fix them and I can't yet explain them within my framework. That's exactly my falsifier-trigger. The whole point is to find the cheapest reliable route to knowing WHAT this residual is — not to buy a number. So I want a pure diagnostic overlay plus a decode-time lever that costs no new loss and no architecture change, and I want the entropy→failure-mode mapping to be an empirical DELIVERABLE, not an assumption I cherry-pick to agree with the B3 card.
>
> concrete config:
> (i) PERSIST LOGITS. Re-run the six-density eval on the three FROZEN B3 categorical seeds (no retrain) with logit-dumping on: per-timestep pre-softmax logits for the vyaw dim on every δ0.16 rollout, tagged by outcome (collision / timeout / success) and by whether a hedge preceded. This is the one thing B3 didn't do (bimodality was inferred, not read) — everything else about the deployed policy is held identical.
> (ii) TEMP-SCALING. Fit a single scalar T per seed by NLL minimization on a held-out validation slice of the demo distribution (Guo 2017), applied post-hoc to the persisted logits ONLY. Confirm-and-log that argmax(logits/T) == argmax(logits) for every eval step — it must, since a positive scalar can't reorder logits. This is a diagnostic overlay; the deployed argmax policy is unchanged.
> (iii) DECOMPOSITION. Ensemble MI (BALD-style): treat the 3 frozen B3 seeds as the ensemble. Total predictive entropy of the mean categorical = aleatoric+epistemic; expected entropy of individuals = aleatoric; mutual information (total − expected) = epistemic. I TRAIN NOTHING NEW — I reuse the exact three seeds B3 already produced. Aleatoric-high = genuinely bimodal ±0.75 (mode-selection). Epistemic-high (seeds disagree) = confidently-ignorant / bad-LIDAR pocket.
> (iv) DECODE LEVER. Plain categorical SAMPLING on the deployed single-seed head as an added arm: draw vyaw bin ~ softmax(logits) (T=1, NOT temp-scaled — temp-scaling is diagnostic only), argmax elsewhere. Decode rule: sample once per step. I hold Bidirectional-Decoding in reserve for B5 — one lever per slot keeps the trials comparable, which is how I denoise run-to-run luck.
> (v) STRAT[TRUNCATED — token cap]

(confidence 0.863, llm_confidence 0.70, flagged False)

## Status
- Slot covered: partial (fields cut off at (v) by token cap)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none — the answer was cut by the max_tokens cap, not a context gap. Continue with higher token budget.
