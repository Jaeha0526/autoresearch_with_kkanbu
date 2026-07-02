# Websearch Report — Stream `d10` (tuning), Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 3 | **WebSearch calls**: 9 | **Cap hit**: no
d10 = tuning-within-constraint (§5 negation, §12.7): no new losses/paradigms/architecture; core MLP immutable; any other hyperparameter fair. No batch-0; brainstormer assigns a fixed runnable-default paradigm upfront (§12.7 names pure_rl/training_config.py or IQL CLI defaults) and anchors to its B0.

## Framing
Anchors (weighted composite): privileged_rl 85.83 (privileged critic — not a plain runnable default), pure_rl 83.0 (PPO, canonical tunable default), pil_control 78.72, pil_trajectory 63.39, offline_rl 62.98 [60.44,65.94].
Dominant pattern: high-density OOD tail collapses. pure_rl 100/100/96/87/69/73; offline_rl 98.7/97.7/92.7/67.3/44.7/35.0. δ=0.12/0.16 carry weights 2.0/2.5 → nearly all composite headroom in this tail. Training δ=0.04 fixed → pure generalization problem.
Noise floor: pure_rl/privileged_rl anchors single-seed; gains within ~±2-3pp are seed/GPU noise. Re-derive anchors each batch with det flags + ≥3 seeds.

## For the brainstormer
- **Likely target = pure_rl PPO** (highest non-privileged runnable default, 83.0; composite dominated by δ=0.12/0.16 tail = exact OOD frontier d10 closes). If IQL instead: highest-leverage knob is expectile τ, not temperature.
- **Top lever for OOD-density generalization: entropy/exploration breadth.** ExpGen result: max-entropy exploration generalizes (reward-invariant, hard to memorize) — a higher/held-high entropy coefficient is the most theory-backed single change. §5-legal (entropy schedules permitted, not curriculum). Caveat: fixed-high beats naive entropy-decay.
- **Regularization toward flat minima (in-scope)**: AdamW weight_decay (decoupled) is fair; LEEP-style regularizers OUT (§5 no new losses). Small/standard minibatch preferred to scaling batch up; if batch raised, scale LR by sqrt(B/B_base) not warmup.
- LR schedule: linear decay defensible (≥cosine in several studies); avoid decaying LR+clip so aggressively that exploration is choked.
- Lower-risk secondary knobs: clip ε 0.2-0.28, GAE-λ 0.9-1.0, slightly lower γ (0.96-0.98), PPO epochs low (2-10) to avoid overfitting each batch.
- Measurement guard: target δ=0.12/0.16 cells, det flags + ≥3 seeds; single-seed gaps under ~2-3pp are noise.

## Citations
- Explore to Generalize in Zero-Shot RL (ExpGen) — https://arxiv.org/pdf/2306.03072
- Reward design + HP tuning generalizable racing — https://www.nature.com/articles/s41598-025-27702-6
- Hyperparameters in RL and How To Tune Them — https://arxiv.org/pdf/2306.01324
- Improving Generalization on ProcGen — https://arxiv.org/html/2410.10905v1
- PPO mobile puzzle (entropy decay counterproductive) — https://arxiv.org/pdf/2007.01542
- Optimal Linear Decay LR Schedules — https://arxiv.org/pdf/2310.07831
- PPO Hyperparameters and Ranges — https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe
- Large Batch Simulation for Deep RL — https://arxiv.org/pdf/2103.07013
- Small batch deep RL — https://arxiv.org/html/2310.03882
