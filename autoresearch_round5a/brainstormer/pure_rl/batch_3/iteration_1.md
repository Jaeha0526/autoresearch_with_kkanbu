# Iteration 1 — Stream `pure_rl`, Batch 3

## Prompt to kkanbu
(verbatim — full summary_so_far, the §4.5 immutables block, and the pure_rl-B3 tailored question with the scope + §5-legality resolution asks. See below.)

You are designing ONE experiment slot: pure_rl-B3 (Round 5a, PPO stream, own-stream anchor composite 83.0). Below is the consolidated context, then the immutables you must design within, then the question.

=== SUMMARY SO FAR (verbatim) ===
[full contents of summary_so_far.md sections 1-6, quoted verbatim in the sent prompt]

=== IMMUTABLES (program.md §5 — design within these; do NOT vary any) ===
1. Perception: LIDAR only — no depth/camera/RGB. 2. Locomotion frozen — joint-controller checkpoint read-only, no fine-tuning, no gradients into it. 3. Environment fundamentals fixed — physics, 30x30 m room, obstacle-generation logic. 4. Evaluation pipeline fixed — six-density sweep with fixed composite weighting; only target density varies. 5. Training-data scale fixed — ~10k-scale demos, no 10x scale-up. 6. Core MLP (512,256,128) immutable — auxiliary modules free. 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant. 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

=== QUESTION ===
Propose ONE experiment for pure_rl-B3 [controlled frozen-loco STOPPING TEST: (a) sinusoidal-excitation system-ID measuring absorbable decel, (b) stopping-distance decomposition deriving an enter-slow threshold, (c) enter-slow prior applied + eval'd with a single swept scalar, paired with the never-run 3-seed k=0.0 NULL]. Return category, motivation, SCOPE DECISION (pure diagnostic vs integrated + the ONE swept axis), concrete config (system-ID protocol + derived prior + swept axis/grid + null arm + restore-continuation from B0 + train δ=0.04 ~15M), expected outcome vs anchor 83.0 (per-density 100/100/96/87/69/73), expected_falsification (two-sided fall-aware 4-part clause). Confirm §5 legality of the system-ID (measurement vs retraining the loco) and of the enter-slow prior (fixed δ=0.04, no curriculum). 1+2 seed staging applies.

## kkanbu response (verbatim)
category: measured-brake-envelope → physically-derived approach-speed prior (integrated).

motivation: B2 already handed me the mechanism — the frozen loco absorbs the brake before any geometric cap engages, median 0.42 m/s² sustained, never the ~2.3 needed to stop in the 0.5m gate. B2's cap never bound because it was a geometric proxy, not the loco's real physics. That's the anomaly I refuse to file away: the whole round has been assuming a borrowed a_max of 1.64 that is simply wrong. For me this comes down to caring about WHY it fails — and here the 'why' is a measurable number about the frozen controller nobody has actually measured. So the experiment IS the measurement: turn B2's observational ~0.42 into a system-ID'd number and let physics, not a hand-tuned scalar, set the enter-slow threshold.

SCOPE DECISION: (ii) INTEGRATED — but staged so the diagnostic is the load-bearing first act. The system-ID runs first (off-policy, no training) and produces the measured decel a_meas; that number is reported as a standalone deliverable that ALSO calibrates the siblings (d06-B3, d11-B4, privileged_rl-B3). Then the enter-slow prior derived from stopping-distance decomposition is applied and eval'd. The ONE swept axis is a SAFETY-MARGIN MULTIPLIER m on the derived threshold — NOT a free scalar. The threshold distance itself is physically fixed by a_meas; m only scales how conservatively I honour it, so attribution stays clean and I'm sweeping one number.

concrete config: (a) System-ID — off-policy, command the frozen loco high-level body-velocity/yaw with sinusoidal-excitation sweeps plus cruise→max-brake steps (from ~1.49 m/s cruise), capture realized velocity, least-squares fit the first-order decel response to get a_meas (expect ~0.5–0.8, converging on B2's 0.42 median). Touches no checkpoint. (b) Derive threshold — stopping_distance = free-running (sensor/processor latency × v) + v²/(2·a_meas). Invert to get the approach speed the nav must be at by a given closest-beam range: v_enter = sqrt(2·a_meas·(range − latency_term)). (c) Prior — a shaping term that penalizes commanded forward speed exceeding m·v_enter at short LiDAR range, restore-continuation from the pure_rl B0 014959 checkpoint, train δ=0.04, ~15M steps, everything else frozen at B0 recipe. WHY it bites where B2's cap did not: B2 capped commanded DECEL (a rate the loco just absorbs) — this caps commanded SPEED entering the gate, derived from the loco's real stopping distance, so the policy arrives already slow enough that the achievable 0.5 m/s² CAN stop it. It respects the brake ceiling instead of fighting it. Swept axis: m ∈ {1.0, 1.5, 2.0}. Null arm: matched 3-seed m=0.0 (prior off, term present, zero coefficient) — the never-run k=0.0 control for clean attribution.

expected outcome: δ0.16 is where this should move — the crash-through-clutter band (69 anchor). I expect δ0.16 +4 to +8pp with the brake-induced falls at δ0.16 dropping from B2's ~4.3% back toward baseline, because arriving slow means the achievable decel actually stops the robot rather than tipping it. δ0.12 should hold (no window-slide this time, since the margin is physically derived not tuned to buy one band), and δ0.01–0.08 should be untouched because the prior only fires at short range / high approach speed, which is rare in open field. Composite modestly up from 83.0, driven almost entirely by the high-density tail.

expected_falsification: The hypothesis that a physically-derived enter-slow prior induces a genuine density-invariant lift on stream pure_rl is FALSIFIED if δ0.16 success does not rise ≥+4pp — OR if that rise comes WITH a δ0.12 giveback, OR with any δ0.01–0.08 regression, OR if the giveback merely migrates into FALLS rather than collisions (checked in the fall-rate, not just collision-rate).

§5 legality: The sinusoidal system-ID is a PURE MEASUREMENT — it commands and observes the frozen loco off-policy with no gradients, no fine-tuning, no checkpoint writes. Reading a black box's response is not touching it; immutable #2 stays clean. The enter-slow prior is legal n[TRUNCATED — response cut off at max_tokens mid-sentence; completion requested in iteration 2].

(graph confidence 0.659, llm_confidence 0.70, flagged=false)

## Status
- Slot covered: yes (complete single-axis proposal: integrated, swept axis = safety-margin multiplier m ∈ {1.0,1.5,2.0}, m=0.0 null)
- Skipped this turn: no
- Reopen candidates resolved: n/a (none in stream)
- Extra context kkanbu requested: none
- OPEN: §5-legality confirmation for the enter-slow prior (immutable #8, no-curriculum) was truncated mid-sentence → one neutral clarifying iteration to (a) complete that legality statement and (b) confirm v_enter/prior is fixed across training steps within a run (per-run constant m, not a step schedule).
