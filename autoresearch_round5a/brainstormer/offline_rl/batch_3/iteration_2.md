# Iteration 2 — Stream `offline_rl`, Batch 3

## Prompt to kkanbu (same session 8a90d9d5-6eec-4f2e-8d97-2fe37b65ac62, learn=False, max_tokens=700)
Your previous answer was cut off mid-sentence at the expected_falsification clause. Please COMPLETE just the expected_falsification, in the required form and making the two-sided instrument quantitative.

Required form: "Hypothesis H about stream offline_rl is FALSIFIED if metric M does not move by Δ ..." — one sentence, with BOTH guard legs explicit:
(a) the d0.16-success rise leg (vs the 35.00 anchor baseline), and
(b) the two-sided giveback guard: the cluttered-scene collision rate must NOT climb past a stated ceiling AND the fall rate must NOT exceed the prior-batch c100 level (B2 c100 d0.16 fall = 4.7%).

Give the explicit numeric thresholds you want (the Δ for the d0.16 rise, the collision ceiling, the fall ceiling), so the analyzer can apply it mechanically. Also state in one extra sentence: under the slide-not-decouple prior, what the SLID (not falsified-but-not-decoupled) outcome looks like vs the DECOUPLED outcome, so the two are distinguishable in the report. Keep it tight. Everything else in your prior answer stands.

## kkanbu response (verbatim)

> Hypothesis H about stream `offline_rl` is FALSIFIED if the δ=0.16 success rate does not rise by Δ ≥ +5pp over the 35.00 anchor baseline (i.e. fails to reach ≥40.0% at δ=0.16) WITHOUT the two-sided giveback guard holding — namely the cluttered-scene δ=0.16 collision rate must NOT climb past a 30% ceiling AND the δ=0.16 fall rate must NOT exceed the prior-batch B2 c100 level of 4.7%; any breach of either guard leg counts as falsified even if the headline δ=0.16 number moves, because that means the rescue was bought by trading collisions or by tipping the rescue into falls rather than by a genuine density-invariant lift. Under the slide-not-decouple prior, the SLID outcome is a near-density window-shift — δ=0.16 fails the +5pp bar OR clears it only by giving back at an adjacent band (δ=0.12) with collisions/falls staying inside guard, signalling the competence window merely translated up one step; the DECOUPLED outcome is δ=0.16 ≥ +5pp with collision ≤30% AND fall ≤4.7% AND no adjacent-band giveback, which is the only signature that distinguishes a real circuit-level decoupling from another slide.
>
> ⚑ Flagged for review (graph: 0.59, llm: 0.42): The graph captures my methodological commitments — two-sided falsifiers, fall-rate guards because 'the giveback hides in falls,' single-axis attribution, and refusing to let coverage masquerade as genuine generalization — but the specific offline_rl numeric thresholds (the prior answer being completed, the 35.00 anchor, the exact collision ceiling) are from a passive observation node at conf=0.30 and are not directly recorded. I am extrapolating the exact Δ and ceiling values from the analogous pure_rl/d10 two-sided-falsifier patterns and the stated B2 c100 fall figure rather than from a retained answer.

(graph confidence 0.59; llm_confidence 0.42; flagged TRUE — flag is about the EXACT numeric thresholds being extrapolated from analogous patterns + the supplied B2 c100=4.7% figure, NOT about the design direction; the methodological commitments themselves are graph-grounded)

## Immutables self-check (§4.5) — run on the assembled config
Config: IQL, fixed expectile 0.7, fixed reward-scale c10, (512,256,128) core (B1 port), v5_clean.hdf5 at δ=0.04, single swept axis β=IQL temperature ∈ {1.0, 3.0, 6.0, 10.0}, matched-step eval at the common 200k checkpoint, density-only six-density sweep.
1. LIDAR only: IQL trains on the V5 75D obs (base + 64 LIDAR + action history); no depth/camera/RGB feature added — OK.
2. Locomotion frozen: only the high-level navigation IQL policy is trained; the loco checkpoint is read-only — OK.
3. Environment fundamentals fixed: train + eval on Go1NavigationForestEnvV5; physics, 30×30 m room, obstacle-gen logic untouched — OK.
4. Evaluation pipeline fixed: the six-density sweep + fixed composite weighting is unchanged; "matched-step" pins WHICH checkpoint step is evaluated (a checkpoint-SELECTION rule), not the eval densities/weights/pipeline — OK.
5. Training-data scale fixed: reuses v5_clean.hdf5 (~10k success-filtered demos) as-is; no regeneration, no 10× scale-up — OK.
6. Core MLP (512,256,128): retained from the B1 port; only β (an AWR loss-temperature hyperparameter) is swept — no architectural change — OK.
7. Env = Go1NavigationForestEnvV5: yes, not V3/variant — OK.
8. No curriculum: β is a fixed scalar per run (each arm = one constant β); reward-scale fixed at c10; training density fixed at δ=0.04, room/obstacle/reward-weights/goal distribution constant across training steps. β is a loss hyperparameter, not a training-distribution schedule — OK.
All 8 clear. Note for builder (non-§5): kkanbu intends "sharper commitment as β rises" — the builder must map that intent to the codebase's actual `temperature` parameter sign (IQL AWR weight ∝ exp(advantage/temperature) vs exp(β·advantage)); this is an implementation-direction detail, not an immutables concern.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
- Immutables self-check: PASS — all 8 §5 immutables respected (positive evidence above)
