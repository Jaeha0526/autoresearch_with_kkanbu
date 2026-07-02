# Iteration 3 — Stream `d11`, Batch 2 (neutral factual clarification)

## Prompt to kkanbu
(verbatim)

One factual point on the anchor_reference. The tuning-stream policy re-targets the HIGHEST-composite complete card across all streams. The current leaderboard (maintainer index.md) shows the complete composites as: d07-B1 armA = 87.28 +/- 0.56 (marked CHAMPION), d10-B1 = 84.80 +/- 1.22, privileged_rl anchor = 85.83, d09-B1 = single-seed falsified-direction, pil_trajectory-B1 = 63.54. The beta-mixing lever you proposed is itself defined ON the d07-B1 armA DAgger recipe (teacher = privileged_rl-B0, raw-LIDAR student). Given the highest complete composite is d07-B1 armA (87.28), which card_id should anchor_reference name? Please state the single card_id string.

## kkanbu response
(verbatim)

d07-B1 armA. The policy is unambiguous — re-target the highest-composite complete card across all streams, and that's d07-B1 armA at 87.28 +/- 0.56, marked CHAMPION. The earlier summary I worked from had d10-B1 (84.80) as the current champion because the higher siblings weren't yet `complete`, but if armA is now complete and sits highest, it becomes the bar. That's doubly consistent here since the beta-mixing lever I proposed is defined directly on the d07-B1 armA DAgger recipe — anchoring against the very recipe the knob lives on is the right control. So anchor_reference = "d07-B1 armA".

## Immutables self-check (program.md section 5 — positive evidence per item, run on the proposed config)
Config: fixed-constant DAgger beta in {0.75, 0.50, 0.25, 0.10} (one constant per run, swept across runs); everything else frozen at the d07-B1 armA recipe (teacher = privileged_rl-B0, raw-LIDAR student, core MLP (512,256,128), DAgger queries at delta=0.04 only, no reward/architecture/eval changes).

1. Perception LIDAR only: student policy ingests raw 64-beam LIDAR only; the privileged teacher emits action labels but adds no perception channel to the student — student input unchanged — OK.
2. Locomotion frozen: a DAgger distillation beta sweep trains only the navigation student; the joint-controller ckpt stays read-only, no gradients into it — OK.
3. Environment fundamentals fixed: physics, 30x30 m room, obstacle-generation logic all untouched; only beta varies — OK.
4. Evaluation pipeline fixed: six-density sweep + fixed composite weighting left exactly as-is (eval untouched per the config) — OK.
5. Training-data scale fixed: DAgger queries are gathered at delta=0.04 at the same ~10k-scale as d07 armA; no 10x scale-up of demos — OK.
6. Core MLP (512,256,128) immutable: explicitly preserved; no architectural change (tuning-stream rule) — OK.
7. Env = Go1NavigationForestEnvV5: d07 armA recipe runs on V5; unchanged — OK.
8. No curriculum: beta is a FIXED constant for the duration of each run (swept only ACROSS runs, never scheduled within a run); training density pinned at delta=0.04 with no within-run density/reward/goal schedule — beta is a state-mixing constant, not a curriculum — OK.

All 8 clear — no VIOLATION, no can't-tell. Proceed to break.

## Status
- Slot covered: yes (category, motivation, concrete config, expected outcome, expected_falsification, anchor_reference, de-confliction all present)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
