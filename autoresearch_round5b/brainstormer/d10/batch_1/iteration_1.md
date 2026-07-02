# Iteration 1 — Stream `d10`, Batch 1

## Design context considered
- **Unknowns (summary §6):** Q1 — is the δ=0.12/0.16 OOD-tail collapse caused by under-exploration / memorization of the fixed δ=0.04 training distribution (B0 optuna drove entropy_cost to 1.7e-4)? Q2 — in-distribution vs OOD composite trade. Q3 — what entropy magnitude broadens without destabilizing. Q4 — single-seed anchor + ±2-3 pp noise floor demands ≥3 det-flag seeds.
- **§12 anchors:** §5 tuning-by-negation ("No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."); §12.7 batch-1 grinds a runnable-default paradigm assigned upfront (`pure_rl/training_config.py` named explicitly). §5 curriculum carveout: "exploration noise / entropy coefficient [schedules] are permitted — these are not curriculum."
- **Immutables (§5):** LIDAR-only; frozen locomotion; env fundamentals fixed; eval pipeline fixed; data scale fixed; core MLP (512,256,128); env=V5; no curriculum (training δ fixed at 0.04).
- **Anchor inventory:** pure_rl 83.0 (single_seed, non-provisional, runnable default) — assigned baseline. privileged_rl 85.83 (higher but a privileged critic, not a plain runnable default — websearch flags it as an unfit tuning base). offline_rl 62.98 [60.44,65.94] (3-seed). pil_control 78.72. pil_trajectory 63.39. No anchor is provisional; no abandoned streams.

## Proposal reasoning
**Why pure_rl PPO as the baseline.** §12.7 requires a runnable default config assigned upfront; `pure_rl/training_config.py` is named in the convention. pure_rl is the highest-composite *runnable-default* paradigm (83.0); privileged_rl's higher 85.83 comes from a privileged critic that is not a plain tunable default and would conflate tuning with the privileged-information advantage. The pure_rl composite is dominated by the δ=0.12/0.16 OOD tail (weights 2.0/2.5) — the exact generalization frontier d10 exists to close.

**Why entropy as the lever (not LR/clip/batch).** The websearch's single strongest, most theory-backed recommendation for OOD-density generalization is exploration breadth: ExpGen shows max-entropy exploration generalizes zero-shot because it is reward-invariant and hard to memorize. The B0 anchor recipe is the worst-case for this: optuna drove `entropy_cost` to 1.7e-4 (near-deterministic), maximizing in-distribution δ=0.04 sharpness at the cost of breadth — a textbook memorization regime. Raising entropy directly tests Q1 and is a single, fully-attributable knob. LR-schedule / clip / GAE-λ / γ are listed as *secondary, lower-leverage* knobs; weight_decay is in-scope but second-order vs entropy. Picking one lever keeps the result attributable (the whole point of the tuning stream).

**Why mutate the B0 recipe rather than train the repo default from scratch.** To make "beat the anchor" attributable, the baseline must equal the anchor by construction. So I replicate the *exact* pure_rl-B0 recipe (same restore-continuation checkpoint, same lr/γ/λ/batch/unroll/timesteps) and change **only** `entropy_cost`. Training the repo default (entropy 0.003, lr 3e-4) from scratch would change many knobs at once and would not reliably reach 83.0, making any delta uninterpretable. Single-lever mutation off the anchor recipe is the cleanest tuning design and matches the §3 "mutate the recipe" discipline.

**Magnitude.** B0=1.7e-4; repo default=3e-3 (~17x); continuous-control PPO common range 1e-3..1e-2. I choose **entropy_cost = 0.005** (~29x B0, ~1.7x the repo default) — clearly high enough to re-broaden the policy and give the ExpGen hypothesis a fair test, while staying inside the standard continuous-control band so the restore-continuation is unlikely to diverge. brax `ppo.train` applies `entropy_cost` as a *constant* scalar (there is no built-in entropy schedule), so "held high" is satisfied by construction and is unambiguously the §5-permitted optimization-side setting (not curriculum, not a decay). Risk: in-distribution cells (100/100/96) may dip; the weighted composite still nets positive if δ=0.12/0.16 rise enough given their 2.0/2.5 weights. Stage-1 single seed will reveal an in-distribution collapse before committing the 2 confirm seeds.

**Alternatives weighed & rejected:** (a) AdamW weight_decay sweep — in-scope but second-order vs entropy; defer to a later batch. (b) LR linear-decay schedule — defensible but the websearch warns decaying LR+clip too aggressively chokes exploration, the opposite of the intended effect. (c) clip ε / GAE-λ / γ tweaks — labelled lower-leverage secondary knobs. (d) entropy *decay* schedule — explicitly cautioned against ("fixed-high beats naive entropy-decay"). (e) repo-default 0.003 — viable but timid given optuna's strong in-distribution pull; 0.005 gives a clearer test.

## Proposal
- **Category:** tuning / exploration-breadth (PPO entropy held high for OOD-density generalization)
- **Motivation:** The pure_rl anchor's composite is bottlenecked by the δ=0.12/0.16 OOD tail (69/73). Its B0 recipe used a near-deterministic entropy_cost=1.7e-4, the memorization regime ExpGen predicts will fail to generalize zero-shot to denser-than-training layouts. Holding entropy high should broaden exploration and lift the tail with minimal in-distribution loss.
- **Concrete config:** Replicate `pure_rl-B0` exactly — pure_rl PPO, V5 75D (action_history_len=3), core MLP (512,256,128) for both policy & value, restore-continuation from `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`, rl_config {learning_rate=0.000846, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8} — and change **only** `entropy_cost: 0.000172 → 0.005` (brax constant scalar, no schedule). Training δ fixed at 0.04. Eval via `main.py evaluate src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/evaluation_config.py` six-density sweep with det flags (`XLA_FLAGS=--xla_gpu_deterministic_ops=true`, `JAX_DEFAULT_MATMUL_PRECISION=highest`). Seed staging (§4.4): stage-1 = 1 training seed; if composite clears anchor+noise, stage-2 = 2 more seeds → 3-seed mean re-anchor.
- **Expected outcome:** Weighted composite rises from the 83.0 anchor to ~**85-88** (>+2-3 pp noise floor), driven by δ=0.12/0.16 climbing from 69/73 toward ~78-83 each, while δ=0.01-0.04 hold ≥95%. Metric that should move: per-density success at δ=0.12 and δ=0.16 (and hence the tail-weighted composite).
- **Expected falsification:** The hypothesis that held-high PPO entropy (0.005 vs B0's 0.000172) improves OOD-density generalization of the pure_rl baseline is FALSIFIED if, across ≥3 det-flag seeds, the weighted composite does not exceed the pure_rl anchor (83.0) by more than the ~±2-3 pp seed/GPU noise floor, or if the δ=0.12/0.16 tail cells do not rise above 69/73.
- **Anchor reference:** `"pure_rl-B0"` (d10 batch-1 grinds the assigned pure_rl baseline; threshold = the pure_rl anchor weighted composite 83.0).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (no prior batch)
- Immutables self-check: pass (see below)

## Immutables self-check (§4.5 — positive evidence on all 8)
1. **Perception LIDAR-only:** obs stays V5 75D = 2 base + 64 LIDAR + 9 action history; no depth/camera/RGB added — OK.
2. **Locomotion frozen:** pure_rl trains only the navigation policy; the joint-controller checkpoint is referenced read-only, no gradients into it — OK.
3. **Environment fundamentals fixed:** same physics, 30×30 m room, obstacle-generation logic; training δ unchanged — OK.
4. **Evaluation pipeline fixed:** identical six-density sweep + fixed composite weighting via the pure_rl `evaluation_config.py`; only target density varies — OK.
5. **Training-data scale fixed:** on-policy PPO, no demo dataset; no 10x data scale-up — OK.
6. **Core MLP (512,256,128) immutable:** policy_hidden_layer_sizes and value_hidden_layer_sizes both stay (512,256,128); only a scalar loss-coefficient changes — OK.
7. **Env = Go1NavigationForestEnvV5:** unchanged; not V3, not a new variant — OK.
8. **No curriculum:** training-time δ stays fixed at 0.04 for every step; entropy_cost is a *constant* scalar (not even a schedule), and §5 explicitly lists "exploration noise / entropy coefficient" as a permitted optimization-side setting, not curriculum — OK.

All 8 clear → proposal finalized.
