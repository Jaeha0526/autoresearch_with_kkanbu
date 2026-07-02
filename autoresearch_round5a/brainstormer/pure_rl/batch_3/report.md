# Brainstormer Report — Stream `pure_rl`, Batch 3

**Stream**: pure_rl
**Batch**: 3
**Total iterations**: 2 (iter 1 = full proposal; iter 2 = neutral §5-legality + null-arm clarification)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in stream)
**kkanbu unreachable events**: 0

## Slot
- **Category**: measured-brake-envelope → physically-derived approach-speed prior (integrated).

- **Motivation** (kkanbu, verbatim): "B2 already handed me the mechanism — the frozen loco absorbs the brake before any geometric cap engages, median 0.42 m/s² sustained, never the ~2.3 needed to stop in the 0.5m gate. B2's cap never bound because it was a geometric proxy, not the loco's real physics. That's the anomaly I refuse to file away: the whole round has been assuming a borrowed a_max of 1.64 that is simply wrong. For me this comes down to caring about WHY it fails — and here the 'why' is a measurable number about the frozen controller nobody has actually measured. So the experiment IS the measurement: turn B2's observational ~0.42 into a system-ID'd number and let physics, not a hand-tuned scalar, set the enter-slow threshold."

- **SCOPE DECISION (the key call, kkanbu verbatim)**: "(ii) INTEGRATED — but staged so the diagnostic is the load-bearing first act. The system-ID runs first (off-policy, no training) and produces the measured decel a_meas; that number is reported as a standalone deliverable that ALSO calibrates the siblings (d06-B3, d11-B4, privileged_rl-B3). Then the enter-slow prior derived from stopping-distance decomposition is applied and eval'd. The ONE swept axis is a SAFETY-MARGIN MULTIPLIER m on the derived threshold — NOT a free scalar. The threshold distance itself is physically fixed by a_meas; m only scales how conservatively I honour it, so attribution stays clean and I'm sweeping one number."
  - i.e. B3 is a single INTEGRATED slot: measure → derive → apply → eval, with the measurement as the load-bearing first deliverable (it also denoises the round's ~1.64 m/s² assumption for the siblings). The single swept axis is the safety-margin multiplier m, NOT a free approach-speed scalar (the threshold distance is physically pinned by a_meas).

- **Concrete config** (kkanbu, verbatim): "(a) System-ID — off-policy, command the frozen loco high-level body-velocity/yaw with sinusoidal-excitation sweeps plus cruise→max-brake steps (from ~1.49 m/s cruise), capture realized velocity, least-squares fit the first-order decel response to get a_meas (expect ~0.5–0.8, converging on B2's 0.42 median). Touches no checkpoint. (b) Derive threshold — stopping_distance = free-running (sensor/processor latency × v) + v²/(2·a_meas). Invert to get the approach speed the nav must be at by a given closest-beam range: v_enter = sqrt(2·a_meas·(range − latency_term)). (c) Prior — a shaping term that penalizes commanded forward speed exceeding m·v_enter at short LiDAR range, restore-continuation from the pure_rl B0 014959 checkpoint, train δ=0.04, ~15M steps, everything else frozen at B0 recipe. WHY it bites where B2's cap did not: B2 capped commanded DECEL (a rate the loco just absorbs) — this caps commanded SPEED entering the gate, derived from the loco's real stopping distance, so the policy arrives already slow enough that the achievable 0.5 m/s² CAN stop it. It respects the brake ceiling instead of fighting it. Swept axis: m ∈ {1.0, 1.5, 2.0}. Null arm: matched 3-seed m=0.0 (prior off, term present, zero coefficient) — the never-run k=0.0 control for clean attribution."
  - **Null arm / staging (iter 2, confirmed)**: m=0.0 = enter-slow term present with zero coefficient → reduces EXACTLY to the B0 recipe (no code-path difference beyond the multiplier). 1+2 seed staging: m-pilot on seed 1, then carry the winning m PLUS the m=0.0 null forward to seeds 2+3.

- **Expected outcome** (kkanbu, verbatim): "δ0.16 is where this should move — the crash-through-clutter band (69 anchor). I expect δ0.16 +4 to +8pp with the brake-induced falls at δ0.16 dropping from B2's ~4.3% back toward baseline, because arriving slow means the achievable decel actually stops the robot rather than tipping it. δ0.12 should hold (no window-slide this time, since the margin is physically derived not tuned to buy one band), and δ0.01–0.08 should be untouched because the prior only fires at short range / high approach speed, which is rare in open field. Composite modestly up from 83.0, driven almost entirely by the high-density tail." (Anchor 83.0, per-density 100/100/96/87/69/73.)

- **Expected falsification** (kkanbu, verbatim): "The hypothesis that a physically-derived enter-slow prior induces a genuine density-invariant lift on stream pure_rl is FALSIFIED if δ0.16 success does not rise ≥+4pp — OR if that rise comes WITH a δ0.12 giveback, OR with any δ0.01–0.08 regression, OR if the giveback merely migrates into FALLS rather than collisions (checked in the fall-rate, not just collision-rate)."

- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence):
  1. **LIDAR only** — the enter-slow prior fires on closest-beam LiDAR range; the system-ID observes body velocity (proprioception already in the obs). No depth/camera/RGB added — OK.
  2. **Locomotion frozen** — system-ID commands + observes the frozen loco off-policy with no gradients, no fine-tuning, no checkpoint writes (kkanbu iter 1: "Reading a black box's response is not touching it"); the nav-side reward prior induces no gradients into the loco — OK.
  3. **Environment fundamentals fixed** — B3 adds only a reward-shaping term; physics, 30×30 room, and obstacle-generation logic are untouched — OK.
  4. **Evaluation pipeline fixed** — eval is the standard six-density sweep with fixed composite weighting; only target density varies; per-density fall_rate is already emitted for the fall-aware falsifier — OK.
  5. **Training-data scale fixed** — pure RL (no demo dataset); restore-continuation ~15M steps from B0, no 10× scale-up — OK.
  6. **Core MLP (512,256,128) immutable** — the intervention is a reward term + a fixed shaping prior; no architecture change to the policy/value MLP — OK.
  7. **Env = Go1NavigationForestEnvV5** — restore-continuation from the B0 V5 checkpoint; no V3, no new variant — OK.
  8. **No curriculum** — kkanbu iter 2 confirmed: a_meas measured ONCE up front and frozen; v_enter a fixed function of range with no step-dependence; m a per-run constant (not ramped/scheduled); training density pinned at δ=0.04 throughout, with room size, obstacle params, reward weights, goal distribution all held constant across steps → a fixed shaping prior, NOT curriculum — OK.
  (Loco-frozen #2 and no-curriculum #8 were the two design-time risk items given the off-policy system-ID and the derived prior; both were explicitly confirmed by kkanbu across iters 1–2.)

- **Anchor reference**: `null` (pure_rl is a paradigm stream — own-stream anchor 83.0 governs; ADR 0009).

- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal); [iteration_2.md](iteration_2.md) (§5-legality + null-arm confirmation).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | measured-brake-envelope → physically-derived approach-speed prior (integrated) | System-ID the frozen loco's absorbable decel a_meas (off-policy sinusoidal-excitation, no checkpoint touch), derive an enter-slow v_enter=√(2·a_meas·(range−latency)) threshold via the stopping-distance decomposition, add a reward prior penalizing commanded speed > m·v_enter at short LiDAR range; restore-continuation from B0, train δ=0.04 ~15M; sweep the single safety-margin multiplier m∈{1.0,1.5,2.0} against the never-run matched 3-seed m=0.0 null; fall-aware 4-part falsifier | filled |
