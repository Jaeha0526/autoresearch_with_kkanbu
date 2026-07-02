# Iteration 1 — Stream `pil_control`, Batch 1

(RE-FIRE: kkanbu MCP now exposed to this subagent. This supersedes the prior
dispatch's infra-failure record. Profile verified active = `scientist` (ADR 0014)
before the first call; all calls `learn=False`; session_id
`e01917ec-34cc-4928-8504-7972474764e5` reused across this invocation.)

## Prompt to kkanbu
You are the taste oracle for stream `pil_control` (Privileged Imitation Learning, velocity behavior cloning), batch 1 of an autonomous robotics-research loop (Go1 quadruped LIDAR navigation). Propose ONE experiment for this slot. Below is the staged context, the hard immutables, the project conventions, and the question.

=== SUMMARY SO FAR (verbatim) ===
## 1. This stream-batch's websearch findings
- PRIMARY steer (kkanbu's own preferred slot from the websearch consult): a no-new-data, training-time covariate-shift regularizer on the standard V5 BC recipe — DART-style observation/input-noise augmentation on fixed v5_clean.hdf5 (Laskey 2017) and/or a Stable-BC stability regularizer (2024, arxiv 2408.06246). Targets the compounding-error mechanism behind the δ=0.12/0.16 OOD drop.
- PAIRED obs-side ablation (2nd strongest): action-history k=0 vs k=1, motivated by copycat/causal-confusion literature (de Haan 2019; Wen 2020) + the R5 action-history copycat note. Cheap, mechanism-revealing; keep k constant elsewhere so obs-dim change isn't a silent confound.
- HOLD the LIDAR encoder FIXED this batch: de-prioritize a density-aware set encoder (PointNet++/attention) — it would let "the encoder handled density" explain any OOD lift, contaminating the single-density control.
- Mechanistic-explainability bar: any winning intervention should be paired with a covariate-shift/copycat mechanism story.

## 2. Project conventions for this stream (program.md §12.4 — verbatim)
- "Action space: 3D velocity directly (Behavior Cloning on (75D_obs, 3D_vel) pairs)"
- "Network: StudentPolicyNetwork (75D → core MLP → 3D output)."
- "Default config: src/navigation/configs/pil_forest_config.py"; "Demo dataset: data/imitation/forest/v5_clean.hdf5"
- "Default training hyperparameters: 600k steps, batch 1024, learning rate 1e-3, cosine schedule, 1000 warmup steps"
- "Action-history length: action_history_len (k ∈ {0,1,2,3}) tunable per §5 — default k=1… Datasets for any k ≤ 3 are sliced from the canonical k=3 / 75D bundle (no re-collection); the input layer auto-adapts."

## 3. Within-stream prior cards (R5) — the B0 recipe you are MODIFYING
- pil_control-B0: BC velocity, pil_mode=True, core MLP [512,256,128] + LIDAR attention, Go1NavigationForestEnvV5, action_history_len=0 → 66D obs, lr 1e-3 cosine, batch 1024, early-stopped ~143k (best 133k), dataset v3_clean.hdf5 (== v5_clean.hdf5[:, :66]). Structured recipe block present, mutable.
- Anchor (state/anchors/pil_control.json): composite_weighted 78.72, WEIGHTED-only ([1,1,1,1.5,2,2.5]/9.0), single_seed, non-provisional, obs_dim 66 (k=0). Per-density: δ0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | δ0.12:70 | δ0.16:62. Failure concentrates in the OOD high-density tail (heaviest weights 2.0/2.5).

## 4. Cross-stream R5 cards relevant to this stream
None — only batch-0 cards exist across all streams.

## 5. Reopen candidates in this stream
None — batch 1 is the first non-seed batch.

## 6. What is UNKNOWN
- Can a no-new-data, training-time covariate-shift regularizer lift the OOD tail (δ=0.12 from 70, δ=0.16 from 62) without sacrificing the near-saturated ID cells, and beat composite 78.72 on a 3-seed basis? Which objective and at what magnitude/coefficient?
- What is the single mutation axis off the B0 recipe? B0 is k=0 (66D). Pick exactly ONE proposal; state what is held fixed.
- What is the precise mechanism story tying the intervention to the compounding-error / covariate-shift failure at high density?
- Magnitude of expected OOD lift vs the 78.72 anchor and the falsification threshold (which δ-cell, by how much).

=== IMMUTABLES (program.md §5) — your proposal MUST respect these; do NOT vary any ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — joint-controller checkpoint read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up. No re-collected demos (augmentation of the fixed v5_clean.hdf5 is OK).
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps. LR/warmup/batch/exploration-noise schedules are NOT curriculum and are permitted.

=== QUESTION ===
Propose one experiment in PIL-Control (velocity behavior cloning) that MODIFIES the B0 recipe along a SINGLE axis to beat composite 78.72, with the explicit aim of lifting the OOD tail δ0.12 (from 70) and δ0.16 (from 62). The websearch PRIMARY steer is a no-new-data training-time covariate-shift regularizer (DART-style obs-noise augmentation on the fixed v5_clean.hdf5, and/or a Stable-BC stability penalty); hold the LIDAR encoder fixed; keep action-history k constant (B0 is k=0) so obs-dim isn't a confound.

Return: category, motivation, concrete config (the exact single mutation off the B0 recipe — augmentation scheme or stability loss, magnitude/coefficient, what is held fixed, training hparams), expected outcome (which δ-cells move, by how much vs the 78.72 anchor, and why), expected_falsification (one sentence of the form 'Hypothesis H about stream pil_control is FALSIFIED if metric M does not move by Δ'), and anchor_reference (this is a paradigm stream, so anchor_reference is null — confirm null).

If you need more context, say what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with a reason.

## kkanbu response
(graph-confidence 0.865; llm_confidence 0.70; flagged=false; turn 1. NOTE: the
response was truncated by the model token cap at "…if the mechan"; the remaining
schema fields — composite estimate, expected_falsification, anchor_reference — were
completed in iteration_2.md within the SAME session, no proposal change.)

Category: training-time covariate-shift regularizer (no new data). I'm taking the PRIMARY steer, and I'm taking DART-style input-noise augmentation alone — not Stable-BC, not both. The reason is that this is exactly the kind of question my whole research is built to answer: the compounding-error story. At high density the policy drifts off the demonstrator's state distribution, its predictions worsen, the error compounds, and the OOD tail collapses (70 at δ0.12, 62 at δ0.16). DART's mechanism is clean and legible — inject noise into the observation at training time so the policy is forced to learn recovery from off-manifold states it would otherwise never see, narrowing the covariate gap the demonstrator never covered. I want exactly one mutation off B0 so the mechanism story isn't contaminated, and noise-injection on the fixed v5_clean.hdf5[:, :66] is the single cheapest, most mechanism-revealing lever. Stable-BC's Lipschitz/stability penalty is a second, different axis with its own confound surface; bundling them would let 'the stability term did it' and 'the noise did it' both explain any lift, and I refuse a result I can't attribute mechanistically.

Concrete config: B0 recipe held verbatim — core MLP [512,256,128] immutable, LIDAR attention encoder FIXED, action_history_len=0 (66D, k constant), Go1NavigationForestEnvV5, lr 1e-3 cosine, batch 1024, 1000 warmup. SINGLE mutation: at each training batch, add zero-mean Gaussian noise to the 66D observation input only, σ scaled per-feature by that feature's empirical std over v5_clean (so the LIDAR and proprioceptive channels are perturbed on comparable terms), at relative magnitude σ_rel = 0.10 of per-feature std. Noise on inputs only, targets untouched, no re-collection — pure augmentation of the fixed dataset, which §5 permits. Run 3 seeds, same early-stopping protocol as B0. If I had one knob to sweep it'd be σ_rel ∈ {0.05, 0.10, 0.20}, but for this single slot I commit to σ_rel=0.10 as the point estimate.

Expected outcome: the near-saturated ID cells (δ0.01:99, 0.02:98, 0.04:92) should be essentially untouched or move within ±1 — that's the constraint I care about, no ID sacrifice. The lift should concentrate exactly where the heaviest weights (2.0/2.5) live: I expect δ0.12 to move from 70 to ~76–80 and δ0.16 from 62 to ~68–72, because input-noise recovery training directly addresses the drift-and-compound failure that dominates dense scenes. Given the [1,1,1,1.5,2,2.5]/9 weighting, an ~8-point lift on the two heaviest cells is what carries composite above 78.72 — I'd expect roughly 82–84 composite if the mechan[TRUNCATED — continued in iteration_2.md]

## Status
- Slot covered: yes (proposal authored; schema completion in iteration_2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed)
- Extra context kkanbu requested: none
