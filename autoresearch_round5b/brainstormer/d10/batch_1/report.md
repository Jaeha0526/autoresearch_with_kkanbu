# Brainstormer Report — Stream `d10`, Batch 1

**Stream**: d10 (proposed topic: `d10_ppo_entropy` — tuning-within-constraint, PPO exploration breadth)
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no prior batch)

> Subdir-rename note for orchestrator: d10 commits its topic this batch to **`d10_ppo_entropy`** (entropy-held-high PPO tuning). Output written to the canonical `brainstormer/d10/batch_1/`; rename the stream dir to `d10_ppo_entropy/` per the d06-d11 convention when actioned.

## Slot
- **Category**: tuning / exploration-breadth (PPO `entropy_cost` held high for OOD-density generalization)
- **Motivation**: The assigned pure_rl baseline's weighted composite (83.0) is bottlenecked by the high-density OOD tail (δ=0.12/0.16 = 69/73, composite weights 2.0/2.5). The B0 anchor recipe was produced with optuna-tuned `entropy_cost=0.000172` — a near-deterministic, memorization-prone regime that ExpGen (arXiv 2306.03072) predicts will fail to generalize zero-shot to denser-than-training layouts. Holding entropy high is the single most theory-backed §5-legal lever to broaden exploration and lift the tail.
- **Concrete config**: Replicate `pure_rl-B0` exactly (pure_rl PPO, V5 75D / action_history_len=3, core MLP (512,256,128) for policy & value, restore-continuation from `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`, rl_config {learning_rate=0.000846, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8}, training δ fixed at 0.04) and change **only** `entropy_cost: 0.000172 → 0.005` (brax constant scalar — no schedule). Eval: `main.py evaluate src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/evaluation_config.py` six-density sweep with det flags (`XLA_FLAGS=--xla_gpu_deterministic_ops=true`, `JAX_DEFAULT_MATMUL_PRECISION=highest`). Seed staging (§4.4): stage-1 single seed; if it clears anchor + noise, stage-2 adds 2 seeds → 3-seed mean.
- **Expected outcome**: Weighted composite rises from the 83.0 anchor to ~85-88 (clearing the ±2-3 pp noise floor), driven by δ=0.12/0.16 climbing from 69/73 toward ~78-83 each, with δ=0.01-0.04 holding ≥95%. The metric to move is tail per-density success (δ=0.12, δ=0.16) and hence the tail-weighted composite.
- **Expected falsification**: The hypothesis that held-high PPO entropy (0.005 vs B0's 0.000172) improves OOD-density generalization of the pure_rl baseline is FALSIFIED if, across ≥3 det-flag seeds, the weighted composite does not exceed the pure_rl anchor (83.0) by more than the ~±2-3 pp seed/GPU noise floor, or if the δ=0.12/0.16 tail cells do not rise above 69/73.
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in iteration_1.md §Immutables self-check). Key item 8 (no curriculum): training δ stays fixed at 0.04 every step; `entropy_cost` is a constant scalar that §5 explicitly lists as a permitted optimization-side setting, not curriculum.
- **Anchor reference**: `"pure_rl-B0"` (d10 batch-1 grinds the assigned pure_rl runnable-default baseline; interesting-threshold = the pure_rl anchor weighted composite 83.0, per orchestrator directive + ADR 0009/0012).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — no prior d10 batch) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | tuning / exploration-breadth | pure_rl PPO, replicate B0 recipe and raise only `entropy_cost` 0.000172→0.005 (held constant) to broaden exploration and lift the δ=0.12/0.16 OOD tail above the 83.0 anchor | filled |
