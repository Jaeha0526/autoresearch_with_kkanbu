# Iteration 1 — Stream `d06`, Batch 2

## Prompt to kkanbu
You are designing ONE experiment for stream `d06` (cross-paradigm combination/improvement), batch 2, in the round-5a quadruped-navigation research loop. You author the slot; I only relay. Below is the packaged context, then the immutables you must design within, then the question.

[CONTEXT: summary_so_far.md included verbatim — sections 1-6: websearch pivot to scheme penalty (closing-speed/inverse-TTC, single scalar; "Don't Freeze, Don't Crash" 2603.06729); program.md 12.6 conventions; d06-B1 corrected 3-seed result (set 71.59 vs fixed_vector 79.20, FALSIFIED-moderate, cardinality-disambiguation mechanism, part-7 architecture-vs-scheme two next moves); no cross-stream/reopen; UNKNOWN = architecture-vs-scheme axis.]

[IMMUTABLES BLOCK (program.md 5), included VERBATIM:
1. Perception: LIDAR only — no depth, camera, or RGB.
2. Locomotion frozen — joint-controller checkpoint read-only; no gradients into it.
3. Environment fundamentals fixed — physics, 30x30 m room, obstacle-generation logic.
4. Evaluation pipeline fixed — six-density sweep with fixed composite weighting; only target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
6. Core MLP (512,256,128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (d=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy) are NOT curriculum and are permitted.]

[AVAILABLE ANCHORS (non-provisional, none abandoned): pure_rl 83.00 | privileged_rl 85.83 | offline_rl 62.98 | pil_control 78.72 | pil_trajectory 63.39. d06/d07 threshold = max of referenced anchor means; within-stream fixed_vector baseline = 79.20.]

QUESTION: Propose ONE experiment for d06 batch 2 improving on the paradigm streams / d06-B1. Open question = architecture-vs-scheme axis from d06-B1 part-7. Two candidate branches, you have spoken to both: (a) ARCHITECTURE — a bearing-preserving obstacle encoder (attention pooling over bearings / soft-argmin angular readout / direction-aware pool) on the frozen (512,256,128) core, recovering the nearest-obstacle DIRECTION the symmetric max+mean pool discarded; (b) SCHEME — a single-coefficient closing-speed / inverse-TTC reward penalty on an RL/restore recipe, fixed-order head, swept as one scalar. Forced to ONE single-axis slot, commit to one and design it concretely. Return category, motivation, concrete config (and if scheme, name the RL/restore backbone exposing the reward channel since d06-B1 was a BC student), expected outcome (metric, magnitude vs 79.20 + threshold anchor, why), expected_falsification (d0.16 tail closes by >=+3 over fixed_vector WITHOUT giving back mid-density; disambiguate reactive-commitment vs bearing-loss), anchor_reference (1-2 paradigm streams). 1+2 seed staging applies. If you need more context, say so. If no compelling proposal, say `skipped` with reason.

## kkanbu response (verbatim; truncated by token cap, completed in iteration_2)
I commit to the SCHEME branch — and not reluctantly. My whole research bet is that the cheapest reliable route to an invariant circuit lives in the training scheme, not the architecture, and my B1 part-7 instinct said exactly this. The decisive logic is in the framing: if a single closing-speed penalty ALONE closes the d0.16 collision tail on the SAME fixed-order head, that's the more important finding, because it means the tail was reactive-commitment — velocity-saturation into clutter — not the bearing-loss the cardinality-disambiguation mechanism implied. That's a genuine disambiguating control, not a both-branches hedge, and it tells me where the real lever is before I spend a slot building a bespoke soft-argmin head no paper has shown closing an OOD tail.

**category**: scheme / training-objective transfer (closing-speed inverse-TTC penalty onto a fixed-order head).

**motivation**: d06-B1's tail was diagnosed as cardinality-disambiguation (steering collapse), but the corrected closed-loop eval refuted the velocity caveat — so I genuinely don't yet know if the tail is bearing-loss or reactive-commitment. The scheme penalty is the control that separates these. If it closes the tail, the expensive architecture branch becomes unnecessary; if it fails, the result fails cleanly INTO the architecture fallback. Either outcome is informative within my own framework, which is my real falsifier.

**concrete config**: Backbone — the closing-speed penalty needs an online reward channel, and B1 was a BC student with none, so I move the fixed_vector head onto the pure_rl PPO restore recipe (same lineage as d10's single-knob TTC work, restore-continuation from the pure_rl B0 checkpoint), fixed-order MLP feeding the immutable (512,256,128) core. Single swept scalar = the coefficient on a soft inverse-TTC penalty: penalty proportional to closing_speed * 1[range < d_gate] (or closing_speed/range near contact), gated on the shortest LiDAR beam. Coefficient has NO literature constant — pilot it over a small range, do not pin it blindly. Everything else held at the B0/B1 recipe; do NOT re-tune entropy. What differs from B1: RL recipe not BC, one new shaping coefficient, same fixed-order head. What differs from existing work: 'Don't Freeze, Don't Crash' shows the signature but the verdict rests entirely on the per-density falsifier here, not borrowed invariance — this penalty is action-dependent so it is NOT Ng-1999 policy-invariant by default.

**expected outcome**: The OOD-tail sub-composite (d0.16) should move; I'd want the d0.16 success to rise >=+3 over fixed_vector's 70.42 tail band, lifting composite above the 79.20 within-stream baseline and toward the pure_rl 83.00 anchor — because if the tail is reactive over-commitment, braking-at[TRUNCATED — completed in iteration_2]

## Status
- Slot covered: partial (design committed; structured fields expected_outcome/expected_falsification/anchor_reference truncated by token cap)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
