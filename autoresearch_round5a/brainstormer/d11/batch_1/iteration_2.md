# Iteration 2 — Stream `d11`, Batch 1

(Iteration 1 documented the prior tool-unavailability BLOCK; this is the first
real kkanbu consult after the re-fire. kkanbu tools now exposed; profile = `scientist`
== ${KKANBU_PROFILE} default (ADR 0014), verified via kkanbu_of_who before first call.)

## Prompt to kkanbu

Round 5a autoresearch, stream **d11** (TUNING — `tuning_within_constraint`), batch **1**. You are the taste oracle; design one experiment. I am a context relay — I will record your answer verbatim and will NOT edit your decision.

=== STAGED CONTEXT (summary_so_far.md, verbatim) ===
Stream class: tuning. Batch-1 tunes a fixed baseline paradigm assigned upfront; anchor_reference = that paradigm's batch-0 card; bar = that paradigm's batch-0 anchor JSON.

§12.7 conventions (verbatim):
- Per §5 "Tuning defined by negation": "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- Batch-1 tunes a fixed baseline paradigm assigned upfront by the brainstormer (a runnable default config in src/navigation).
- Later batches re-target the current champion. Streams 10 and 11 may share a target or diverge.
- Eval pipeline immutability applies (§5) — no carveout to "fix" eval bugs locally.

Within-stream prior cards: NONE. d11 is the stream's first batch. No d11 anchor.

UNKNOWN to resolve:
1. Target paradigm.
2. Single-knob lever for it, a clean A/B mutating the REAL batch-0 recipe.
3. Direction + magnitude of the mutation + the expected_falsification clause.

=== ORCHESTRATOR CORRECTION (important) ===
The d11 websearch originally assigned target = `pure_rl` (PPO entropy coefficient). PROBLEM: d10's batch-1 independently took the SAME `pure_rl` / PPO-entropy target+lever. §5/§12.7 permit d10 and d11 to share a target, but the orchestrator's standing preference is to BROADEN tuning coverage. So for d11 you MUST RE-TARGET to a DIFFERENT, non-provisional paradigm than pure_rl. Choose ONE of:
  - privileged_rl  (anchor composite 85.83)
  - pil_control    (anchor composite 78.72)
  - pil_trajectory (anchor composite 63.39)
  - offline_rl     (anchor composite 62.98)
All four are non-provisional and numerically usable; no abandoned streams. anchor_reference = the chosen paradigm's batch-0 card (e.g. "privileged_rl-B0"); the bar is that paradigm's batch-0 anchor JSON.

=== REAL batch-0 recipes (mutate the REAL recipe, not pristine config) ===
privileged_rl-B0 (asymmetric PPO, 85.83): rl_config = {entropy_cost: 0.0112, learning_rate: 0.0005, discounting: 0.9951, gae_lambda: 0.9542, batch_size: 6400, unroll_length: 25, num_timesteps: 5e8}; restore-continuation from .../000125798400. Per-density: d0.01=99,d0.02=100,d0.04=99,d0.08=91,d0.12=89,d0.16=64 (steep drop at d0.16).
pil_control-B0 (BC velocity, 78.72): rl_config = {learning_rate: 0.001, batch_size: 1024, lr_schedule: cosine, warmup_steps: 1000, min_lr_ratio: 0.01, plateau_factor: 0.5, plateau_patience: 5, patience: 20, early_stopping: true}; MLP [512,256,128]; ~143k steps. Per-density: d0.01=99,d0.02=98,d0.04=92,d0.08=83,d0.12=70,d0.16=62.
pil_trajectory-B0 (BC trajectory, 63.39): rl_config = {learning_rate: 0.001, batch_size: 1024, lr_schedule: CONSTANT, warmup_steps: 0, min_lr_ratio: 0.01, patience: 20}; MLP [512,256,128]; trajectory_horizon: 10, trajectory_scale: 5.0; ~118.5k steps. Per-density: d0.01=98,d0.02=94,d0.04=77,d0.08=62,d0.12=48,d0.16=45 (weakest; known underperformer).
offline_rl-B0 (IQL mixed-quality, 62.98): rl_config = {learning_rate: 0.0003, batch_size: 256, discount: 0.99, lr_schedule: cosine, warmup_steps: 1000, num_steps: 600000 (early-stopped ~200k), steps_per_update: 100, target_update_rate: 0.005, expectile: 0.7, temperature: 3.0, awr_clip_max: 5.0, awr_max_weight: 20.0, critic_weight_decay: 1e-4, use_layer_norm: true, use_attention: true}; reward path_following. Per-density: d0.01=99,d0.02=98,d0.04=93,d0.08=67,d0.12=45,d0.16=35 (steep high-density collapse).

=== program.md §5 IMMUTABLES (your proposal MUST respect these; do not vary any) ===
1. Perception: LIDAR only — no depth/camera/RGB.
2. Locomotion frozen — joint-controller checkpoint read-only.
3. Environment fundamentals fixed — physics, 30x30 m room, obstacle-generation logic.
4. Evaluation pipeline fixed — six-density sweep, fixed composite weighting; only target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
6. Core MLP (512,256,128) immutable — auxiliary modules free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy coefficient) are NOT curriculum and are permitted.

TUNING-BY-NEGATION (this stream): hyperparameters/schedules ONLY. No new losses, no new paradigms, no architectural changes. Core MLP immutable. Any other hyperparameter is fair. Single clean A/B (one knob).

=== YOUR TASK ===
Propose ONE experiment. Return: target paradigm (not pure_rl); anchor_reference; category; motivation; concrete config (single knob, baseline value, new value, all else held); expected outcome; expected_falsification ("Hypothesis H about stream d11 is FALSIFIED if metric M does not move by Δ"). If no compelling target, propose `skipped` with reason.

## kkanbu response

Target: privileged_rl, anchor_reference "privileged_rl-B0". Category: discounting-horizon-tuning.

Motivation: For me the whole point of this work is out-of-distribution density generalization — I train at one density and care most about what survives at the densities I never trained on. privileged_rl is the strongest paradigm at 85.83, but it has one clean, mechanistically interpretable failure: a steep cliff at d0.16 (89→64). That's not a uniform degradation, it's a specific collapse at the hardest density, and that's exactly the kind of anomaly I refuse to file away. The asymmetric critic theory says the privileged critic kills aliasing but lets the LIDAR-only actor lean on training-density structure; a very aggressive discounting (0.9951, effective horizon ~200 steps) makes the value estimate reward long-horizon paths that the actor learned to thread at low density. At d0.16 those long horizons get cluttered and the far-sighted value signal becomes brittle. I want to test whether shortening the effective horizon trades a sliver of in-distribution score for a more robust, locally-reactive policy that holds up in the dense OOD tail. One knob, clean A/B, and I can explain the prediction mechanistically — which is the only kind of result I count as real.

Concrete config: change discounting from 0.9951 (effective horizon ~204 steps) to 0.985 (effective horizon ~67 steps). Everything else held exactly at privileged_rl-B0: entropy_cost 0.0112, learning_rate 0.0005, gae_lambda 0.9542, batch_size 6400, unroll_length 25, num_timesteps 5e8, same restore-continuation. Single knob.

Expected outcome: the OOD tail metric (d0.16, and to a lesser extent d0.12) should move UP by at least +5 absolute (d0.16 from 64 toward ~70+), because a shorter horizon biases the policy toward local obstacle reactivity that degrades more gracefully as density rises. I expect a small in-distribution cost (d0.01–d0.04 may dip 0–2 points) since long-horizon credit assignment helped there. Net composite: I'd hope for roughly flat-to-slightly-positive vs 85.83, but the result I actually care about is the SHAPE of the per-density curve flattening at the high end, not the headline number.

expected_falsification: "The hypothesis that privileged_rl's d0.16 cliff is driven by over-long effective horizon is FALSIFIED if shortening discounting to 0.985 does not raise the d0.16 per-density success by at least +5 absolute (and instead leaves it within noise of 64 or lowers it)."

(llm_confidence 0.58; graph_confidence 0.813; flagged=false. uncertainty_reasoning: graph strongly supports the framing — OOD density generalization as the real test, mechanistic understanding over raw score, single-knob clean controls, refusing to file away the anomalous d0.16 cliff; the specific numeric value of the new discount is kkanbu's own design call within that frame.)

## Immutables self-check (§4.5) — positive evidence per item

1 LIDAR only: config changes only the discount factor (γ); perception stays LIDAR-only actor / privileged critic — OK.
2 Locomotion frozen: no joint-controller fine-tuning; restore-continuation is the navigation policy only — OK.
3 Env fundamentals fixed: same Go1NavigationForestEnvV5 physics, 30x30 room, obstacle-gen — OK.
4 Eval pipeline fixed: no eval change; six-density sweep + composite weighting untouched — OK.
5 Training-data scale fixed: privileged_rl is on-policy RL (no demo dataset); num_timesteps held at 5e8 — OK.
6 Core MLP (512,256,128) immutable: discounting is a scalar hyperparameter; no architectural change — OK.
7 Env = V5: privileged_rl-B0 trains on Go1NavigationForestEnvV5 — OK.
8 No curriculum: γ is a constant optimization-side hyperparameter (not scheduled across steps); training obstacle density stays fixed at δ=0.04, room/obstacle params/reward weights/goal distribution unchanged across training steps — OK.

All 8 clear → break.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in stream)
- Extra context kkanbu requested: none
