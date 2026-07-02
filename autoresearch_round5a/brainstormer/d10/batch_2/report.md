# Brainstormer Report — Stream `d10`, Batch 2

**Stream**: d10
**Batch**: 2
**Total iterations**: 2
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: reward-shaping single-coefficient sweep (closing-speed commitment penalty). [iteration_1.md]
- **Motivation** (kkanbu, verbatim): "B1's entropy knob bought delta0.12 (+11pp) but gave back delta0.16 (-3pp) — that's a coverage-window-slide, not the density-invariant competence I actually care about. The mechanism diagnosis is sharp and it's exactly the kind of orphan-result-converging-into-an-intuition I trust: the delta0.16 failures are collision-dominated, zero timeouts, 70% charging through 1-2 low-clutter obstacles at +68% closing speed. That's not a cornered-agent problem, it's a reactive-braking COMMITMENT problem. So the right knob attacks closing-speed-at-short-range directly, holding everything else at the B1/B0 recipe. I want the cheapest single-axis lever that could induce genuine reactive competence rather than just sliding the window again."
- **Concrete config** (kkanbu, verbatim): "Restore-continuation from pure_rl-B0's 014959 checkpoint (same as B1). Add ONE reward term to the PPO objective: penalty = -k * closing_speed * 1[min_beam_range < d_gate], where closing_speed is the component of velocity toward the nearest obstacle and the gate is a short fixed LiDAR range. The single SWEPT scalar is k (the penalty coefficient). Hold the gate d_gate fixed in the recipe (don't co-sweep two knobs — that defeats the single-axis control), and hold entropy_cost at the B0 value — explicitly do NOT re-tune entropy, since that's the falsified lever. Everything else (LR, batch, network core 512/256/128, training density delta=0.04, demos, env) frozen. Because there is NO literature constant for k, I pilot it: a small single-seed range-sweep first (a few values spanning under- to over-braking) to locate the band that lifts delta0.16 without globally over-braking, THEN run the chosen k at 3 seeds against the champion. Pilot, don't pin blindly."
- **Expected outcome** (kkanbu, verbatim): "At the right k, delta0.16 success should rise >=~+4pp vs the d10-B1 champion (currently ~73 at delta0.16 per the B0 anchor mapping) while delta0.12 holds — composite roughly flat-to-modestly-up, since the gain is a tail fix not a global shift. I'm honestly more interested in the per-density shape than the composite number: a genuine fix shows up as delta0.16 lifting WITHOUT delta0.12 sagging and WITHOUT the low bands moving. Note the load-bearing caveat: this penalty is action-dependent, so it is NOT Ng-1999 policy-invariant — I'm not borrowing any invariance proof. The 'genuine fix' verdict rests ENTIRELY on the per-density falsifier."
- **Expected falsification** (kkanbu, verbatim): "The closing-speed-commitment hypothesis for d10-B2 is FALSIFIED if, at the piloted coefficient k, delta0.16 success does NOT rise >=~+4pp over the d10-B1 champion WHILE holding delta0.12 (i.e., delta0.12 gives back its gains — not a genuine per-density lift but another window-slide), OR if the delta0.16 gain is bought by a global-slowdown mirror-image effect that regresses any of the low-density bands delta0.01-0.08 below the champion — a too-strong braking penalty that purchases delta0.16 by over-braking everywhere and dragging down the low bands is a FAIL, not a fix; only a delta0.16 lift WITHOUT delta0.12 giveback AND WITHOUT low-band regression counts as a genuine density-invariance fix."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence, no flagged violations). (1) LIDAR-only: gate uses min_beam_range LiDAR + existing velocity action, no new perception. (2) Loco frozen: PPO nav restore-continuation, no loco gradients. (3) Env fundamentals: physics/room/obstacle-gen unchanged, only the reward objective gains one term. (4) Eval pipeline: standard six-density sweep + fixed composite, eval code unchanged. (5) Data scale: pure_rl, no demos, nothing scaled. (6) Core MLP (512,256,128): explicitly frozen; reward term touches objective not architecture. (7) Env V5: same 014959 V5 checkpoint as B1. (8) No curriculum: training delta=0.04 fixed; coefficient k constant within a run (swept only across runs in the pilot), gate fixed, no density/room/goal ramp; reward-term addition is an allowed §5 objective change, constant across training. Full evidence in iteration_2.md.
- **Anchor reference**: `d10-B1` (kkanbu, verbatim) — the current highest-composite `complete` card across all streams (84.80, 3-seed), per §12.7 later-batch re-targeting. The genuine-lift bar is judged per-density (delta0.16 / delta0.12 / low-band guards) against this champion.
- **Source iteration**: [iteration_1.md](iteration_1.md) (category/motivation/config/expected-outcome) + [iteration_2.md](iteration_2.md) (completed expected_falsification + anchor_reference).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d10-B1 is complete, not skipped; reopen_candidate=false) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | reward-shaping single-coefficient sweep (closing-speed commitment penalty) | Add ONE PPO reward term `-k * closing_speed * 1[min_beam_range < d_gate]` on the pure_rl-B0 014959 restore recipe; sweep the single scalar k (gate fixed, entropy NOT re-tuned, all else frozen); pilot k then 3-seed vs champion d10-B1 | filled |
