# Summary So Far — Brainstormer, Stream `pure_rl`, Batch 3

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/pure_rl/batch_3/report.md` (+ iteration_1/2).
- **THE MEASUREMENT IS THE EXPERIMENT.** Field robustly confirms (REASAN arXiv 2512.09537; arXiv 2605.15782) that nav-safety work bounds command MAGNITUDE / geometric position envelopes but NOBODY measures/respects a frozen controller's realized BRAKING envelope. B3's controlled frozen-loco stopping test is genuinely under-served prior art.
- **Load-bearing transfer (a) — characterization method:** measure the frozen loco's true absorbable sustained decel via SINUSOIDAL-EXCITATION SYSTEM-ID — command high-level body-velocity/yaw sweeps off-policy (incl. cruise→max-brake steps), capture realized velocity, least-squares the response. Touches NO checkpoint → respects the locomotion-read-only immutable. Run at fixed δ=0.04. Industrial analog: ABB braking-distance simulator (report §For-the-brainstormer).
- **Load-bearing transfer (b) — converter:** feed the measured decel into the textbook STOPPING DISTANCE = free-running distance (sensor/processor latency) + braking distance (v²/2a) decomposition → a PRINCIPLED enter-slow / approach-speed threshold (a physically-derived margin, NOT a hand-tuned scalar). [cite: Korea Science/JEET JAKO201635551194441]
- **Discipline kkanbu is non-negotiable on** (websearch §46): (1) matched 3-seed **k=0.0 NULL** for clean attribution (never run); (2) sweep only ONE approach-speed scalar; (3) two-sided fall-aware falsifier — δ0.16 ≥+4pp WITHOUT δ0.12 giveback, no δ0.01-0.08 regression, giveback in FALLS not just collisions.
- **Round-level:** the measured decel budget CALIBRATES sibling approach-horizon fixes (d06-B3, d11-B4, privileged_rl-B3) that currently assume ~1.64 m/s²; B2 measured ~0.5-0.8. Corroboration for the card: arXiv 2405.01792 independently reports legged low-level policies mis-track / FALL under high/jumpy velocity commands.

## 2. Project conventions for this stream (program.md §12.1 pure_rl — verbatim anchors)
- "Default training config: `src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/training_config.py`"
- Reward weighting: "`collision = -10`... `fall = -50`, `goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`, `boundary = -0.5`" and "`velocity_smoothness = -1`: kkanbu-tunable knob (streams 1-2 and 10-11)"
- "Training steps: ~15M" · "Critic: symmetric (sees same obs as actor — no privileged info)"
- "Action-history length: kkanbu-available knob `action_history_len ∈ {0,1,2,3}`... R5 default **k=1**"
- §5 immutables (verbatim): "**Locomotion layer**: frozen." · "**Training distribution is fixed throughout training (no curriculum learning).** The training-time obstacle density (δ=0.04)... must not vary across training steps... Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
Anchor: `state/anchors/pure_rl.json` — composite_weighted **83.0** (single-seed B0, non-provisional; per-density 100/100/96/87/69/73; ckpt `...075218/.../000298188800`).
- **pure_rl-B0** — PPO V5 baseline (k=3, recipe = optuna best_params + restore-continuation from `...014959/.../000402739200`; rl_config entropy 0.000172 / lr 0.000846 / disc 0.9908 / gae 0.9359 / batch 10240 / unroll 20). The recipe to mutate for restore-continuation.
- **pure_rl-B1** — entropy-as-density-invariance: FALSIFIED. Entropy widening slid a single close-range speed operating point (deterministic-mean shift, vx-std flat, lag-1 autocorr≈0.999), a coverage-window-shift not a lift. Closed the entropy lever.
- **pure_rl-B2** — cone-gated (C3BF) decel-capped braking-commitment reward, sweep k∈{0,0.15,0.3,0.6}: **FALSIFIED** (3-seed 85.33 vs anchor 83.0; clears anchor CI but window-SLID: δ0.12 +14.3pp, δ0.16 **-5.0pp** — opposite band from prediction). Mechanism (parts 6/7): the **FROZEN-LOCOMOTION BRAKE CEILING**. Command-vs-absorb nail: across ~20k strong-brake commands (vx<-0.5) at cruise, the frozen loco lands a MEDIAN **0.42 m/s²** sustained decel; only ~13% ever reach >1.0; essentially never lands the ~2.3 needed to stop within the 0.5m gate. a_max borrowed 1.64 was OPTIMISTIC; empirical rollout envelope ~0.5-0.8. δ0.16 falls 4.3% (~81% brake-induced tip-over). Same wall in 5 streams.
- **B2 part 7 open question (verbatim intent):** "the round-level pivot the 5-stream convergence justifies is the controlled loco stopping test... take the frozen controller off-policy, command a maximal sustained brake from cruise (~1.49 m/s) and measure the actual achievable decel curve and stopping distance. That number is the falsifier... And I'd pair it with the 3-seed matched k=0.0 null I never ran." B2 part 6 unanswered-Q (3): "a_max is estimated observationally... a direct frozen-loco stopping-distance experiment would pin the ceiling exactly."

## 4. Cross-stream R5 cards relevant to this stream
Not surfaced in-depth (kkanbu-discipline §5: no cross-stream contamination). The websearch already carries the round-level framing that d06-B3/d11-B4/privileged_rl-B3 assume ~1.64 m/s² and would be calibrated by B3's measured number — surfaced as the slot's cross-stream VALUE, not as a design input.

## 5. Reopen candidates in this stream
None. B1.reopen_candidate=false, B2.reopen_candidate=false.

## 6. What is UNKNOWN (the questions kkanbu's proposal must resolve)
1. **Scope for a SINGLE slot:** is B3 a pure diagnostic (sinusoidal system-ID → report a decel number, no nav training) OR an integrated measure→derive→apply→eval nav experiment? The websearch frames it as BOTH. kkanbu must fix the exact scope: the likely shape is (a) system-ID measures the decel budget, then (b) an enter-slow approach-speed prior derived from the stopping-distance decomposition is applied and eval'd, swept on the SINGLE approach-speed scalar (or a safety-margin multiplier on the derived threshold). Keep it single-axis.
2. **§5 legality:** confirm the sinusoidal system-ID (commanding the frozen loco off-policy + observing realized velocity) does NOT retrain/modify the loco — it is a measurement, loco stays read-only/frozen (immutable #2). And the enter-slow prior is a pure_rl reward/nav-side shaping trained at fixed δ=0.04 (no curriculum, immutable #8).
3. **What exactly is the swept axis and its grid**, including the never-run matched **3-seed k=0.0 NULL** as the clean-attribution control arm.
4. **The fall-aware 4-part falsifier** (δ0.16 ≥+4pp; no δ0.12 giveback; no δ0.01-0.08 regression; giveback checked in FALLS) restated for this slot.
5. **How the derived enter-slow prior uses the MEASURED decel** (not the assumed 1.64) — the mechanism that makes this different from B2's decel-capped cone term (which was absorbed before its cap bound because the cap was set by a geometric proxy, not a measured budget).
