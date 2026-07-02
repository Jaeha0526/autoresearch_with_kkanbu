# Hyperparameter Search Documentation

## Overview

This document provides comprehensive guidance on hyperparameter optimization for navigation training using the `hparam_search.py` utility. The system supports three search strategies: grid search, random search, and Bayesian optimization using Optuna.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Search Strategies](#search-strategies)
3. [Search Space Configuration](#search-space-configuration)
4. [Usage Examples](#usage-examples)
5. [Results Analysis](#results-analysis)
6. [Best Practices](#best-practices)
7. [Advanced Features](#advanced-features)

## Quick Start

```bash
# Random search with 50 trials
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy random \
    --num-samples 50

# Bayesian optimization with 30 trials
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy bayesian \
    --num-samples 30
```

## Search Strategies

### 1. Grid Search

**Best for**: Small search spaces, exhaustive exploration

Grid search evaluates every possible combination of hyperparameters.

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/small_grid.json \
    --strategy grid
```

**Pros**:
- Guarantees finding global optimum within search space
- Reproducible and systematic
- Easy to understand and debug

**Cons**:
- Exponential complexity: with n parameters and k values each, requires k^n trials
- Inefficient for large search spaces
- Doesn't adapt based on results

**When to use**: When you have ≤4 parameters with ≤5 values each (≤625 trials)

### 2. Random Search

**Best for**: Large search spaces, establishing baselines

Random search samples hyperparameter combinations uniformly at random.

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy random \
    --num-samples 100 \
    --seed 42
```

**Pros**:
- Scales well to high dimensions
- More efficient than grid search for many problems
- Good baseline for comparison
- Easy to parallelize
- No assumptions about parameter importance

**Cons**:
- No learning from previous trials
- May waste time on clearly bad regions
- No guarantee of convergence
- Results can vary significantly

**When to use**:
- Initial exploration of large search spaces
- When you have limited computational budget
- As a baseline to compare against Bayesian optimization

### 3. Bayesian Optimization (Recommended)

**Best for**: Expensive function evaluations, adaptive search

Uses Tree-structured Parzen Estimator (TPE) via Optuna to intelligently suggest hyperparameters.

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy bayesian \
    --num-samples 50 \
    --risk-tolerance 0.3
```

**Pros**:
- Learns from previous trials
- Efficiently explores promising regions
- Handles mixed parameter types (continuous, integer, categorical)
- Balances exploration vs exploitation
- Typically finds good solutions faster

**Cons**:
- More complex implementation
- Requires Optuna dependency
- Less interpretable than grid/random
- May get stuck in local optima

**When to use**:
- Training is expensive (>10 minutes per trial)
- You have a reasonable computational budget (20-200 trials)
- You want the best possible performance

### 4. Multi-Fidelity Optimization (Recommended for Expensive Training)

**Best for**: Expensive training with early elimination of poor configurations

Multi-fidelity combines Bayesian optimization with progressive training and early stopping.

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --strategy bayesian \
    --num-samples 30 \
    --enable-multifidelity \
    --fidelity-schedule 0.2,0.5,1.0 \
    --pruning-patience 1
```

**How it works**:
1. **Stage 1**: Train for 20% of timesteps (2M) - quick screening
2. **Stage 2**: Train for 50% of timesteps (5M) - medium evaluation
3. **Stage 3**: Train for 100% of timesteps (10M) - full training
4. **Early stopping**: Prune poor performers after stage 1 or 2

**Pros**:
- **5-10x speedup** by eliminating bad configs early
- Maintains Bayesian optimization benefits
- Configurable fidelity schedule and pruning patience
- Robust to training noise

**Cons**:
- Requires Optuna dependency
- May occasionally prune configs that would improve with more training
- More complex than standard approaches

**When to use**:
- Training takes >30 minutes per full trial
- You want maximum efficiency with limited compute budget
- You're using Bayesian optimization (required)

## Search Space Configuration

Create a JSON file defining your hyperparameter ranges:

```json
{
  "learning_rate": [0.0005, 0.001, 0.002, 0.003],
  "gae_lambda": [0.95, 0.98, 0.99, 0.995],
  "num_updates_per_batch": [4, 8, 12, 16],
  "entropy_cost": [0.0001, 0.0005, 0.001],
  "network_factory.policy_hidden_layer_sizes": [
    [64, 64],
    [128, 64],
    [96, 64],
    [32, 32]
  ],
  "discounting": [0.99, 0.995, 0.999]
}
```

### Parameter Types

**Continuous parameters**: Use lists of float values
- For Bayesian: Treated as ranges [min, max]
- For Grid/Random: Exact values to sample

**Integer parameters**: Use lists of integer values
- For Bayesian: Treated as ranges [min, max]
- For Grid/Random: Exact values to sample

**Categorical parameters**: Use lists of any values
- Network architectures: `[[64,64], [128,64]]`
- Activation functions: `["relu", "tanh", "swish"]`
- Optimizers: `["adam", "sgd", "rmsprop"]`

## Usage Examples

### Basic Random Search

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy random \
    --num-samples 30 \
    --output-dir data/navigation/hparam_search \
    --seed 42
```

### Bayesian Optimization with Risk Control

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy bayesian \
    --num-samples 50 \
    --risk-tolerance 0.5 \
    --export-best-config src/navigation/configs/best_trial.py
```

### Multi-Fidelity Optimization with Early Stopping (Recommended)

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy bayesian \
    --num-samples 30 \
    --enable-multifidelity \
    --fidelity-schedule 0.2,0.5,1.0 \
    --pruning-patience 1 \
    --risk-tolerance 0.5
```

### Quick Grid Search for Debugging

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/debug_grid.json \
    --strategy grid \
    --num-timesteps 1000000  # Shorter training for quick iteration
```

### Resume Interrupted Search

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --search-space configs/hparam_search/search_space.json \
    --strategy random \
    --num-samples 100 \
    --resume  # Skips completed trials
```

## Results Analysis

### Output Files

Each search run creates:

1. **`summary.json`**: Complete results with all trial data
2. **Experiment directory**: `Go1NavigationEnv_YYYYMMDD_HHMMSS/`
3. **Trial directories**: `trial_000/`, `trial_001/`, etc.
4. **Checkpoints**: Model weights for each trial

### Risk-Adjusted Scoring

The system uses a risk-adjusted score to balance reward and stability:

```
risk_adjusted_score = reward_mean - risk_tolerance × reward_std
```

- **reward_mean**: Average episodic reward
- **reward_std**: Standard deviation of episodic reward
- **risk_tolerance**: How much you penalize variance (default: 0.5)

**Risk tolerance examples**:
- `0.0`: Only cares about mean reward (risk-neutral)
- `0.5`: Balanced approach (default)
- `1.0`: Heavily penalizes variance (risk-averse)

### Best Trial Selection

```bash
# View best configuration
python -c "
import json
data = json.load(open('data/navigation/hparam_search/summary.json'))
successful = [t for t in data if t['error'] is None]
best = max(successful, key=lambda t: t['reward_mean'] - 0.5 * t['reward_std'])
print(f'Best trial: {best[\"trial_id\"]}')
print(f'Reward: {best[\"reward_mean\"]:.3f} ± {best[\"reward_std\"]:.3f}')
print(f'Hyperparameters: {best[\"overrides\"]}')
"
```

## Best Practices

### 1. Search Space Design

**Start broad, then narrow**:
```json
{
  "learning_rate": [0.0001, 0.0003, 0.001, 0.003, 0.01],
  "gae_lambda": [0.9, 0.95, 0.98, 0.99, 0.995]
}
```

**Use logarithmic spacing for learning rates**:
```json
{
  "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
}
```

**Include reasonable defaults**:
Always include values you know work reasonably well.

### 2. Computational Budget

**Trial count recommendations**:
- Grid search: n^k combinations (where n=values, k=parameters)
- Random search: 50-200 trials for initial exploration
- Bayesian optimization: 20-100 trials for refinement

**Training time per trial**:
- Use `--num-timesteps` to shorten training during search
- Full training: 15M+ timesteps for final evaluation
- Search phase: 5-10M timesteps for faster iteration

### 3. Search Strategy Workflow

```
1. Grid search (small space) → Understand parameter sensitivity
2. Random search (large space) → Establish baseline performance
3. Bayesian optimization → Find optimal configuration
4. Final validation → Train best config with full timesteps
```

### 4. Monitoring and Analysis

**Track progress**:
```bash
# Monitor current best
watch -n 30 'python -c "
import json
data = json.load(open(\"data/navigation/hparam_search/summary.json\"))
successful = [t for t in data if t[\"error\"] is None]
if successful:
    best = max(successful, key=lambda t: t[\"reward_mean\"] - 0.5 * t[\"reward_std\"])
    print(f\"Trials: {len(successful)}/{len(data)}\")
    print(f\"Best: {best[\"reward_mean\"]:.3f} ± {best[\"reward_std\"]:.3f}\")
"'
```

**Identify patterns**:
- Which network architectures work best?
- Is there correlation between learning rate and reward?
- Do certain parameter combinations always fail?

## Advanced Features

### 1. Risk Tolerance Tuning

Adjust based on your deployment requirements:

```bash
# Conservative (prefers stable policies)
--risk-tolerance 1.0

# Aggressive (maximum reward, accepts instability)
--risk-tolerance 0.1

# Balanced (default)
--risk-tolerance 0.5
```

### 2. Custom Search Spaces

**Conditional parameters**:
```json
{
  "optimizer": ["adam", "sgd"],
  "adam_beta1": [0.9, 0.95, 0.99],
  "sgd_momentum": [0.0, 0.9, 0.95]
}
```

**Network architecture search**:
```json
{
  "network_factory.policy_hidden_layer_sizes": [
    [32],
    [64],
    [128],
    [32, 32],
    [64, 64],
    [128, 64],
    [64, 32],
    [128, 128, 64]
  ]
}
```

### 3. Multi-Objective Optimization

While the current system optimizes a single risk-adjusted score, you can extend it:

```python
# Custom objective combining multiple metrics
def custom_objective(metrics):
    reward_score = metrics['reward_mean'] - 0.5 * metrics['reward_std']
    efficiency_score = metrics['reward_mean'] / metrics['training_time']
    return 0.7 * reward_score + 0.3 * efficiency_score
```

### 4. Parallel Execution

For faster searches, run multiple trials in parallel:

```bash
# Split search across multiple GPUs/machines
python src/navigation/hparam_search.py Go1NavigationEnv \
    --strategy random --num-samples 25 --seed 1 &
python src/navigation/hparam_search.py Go1NavigationEnv \
    --strategy random --num-samples 25 --seed 2 &
```

### 5. Export Best Configuration

Automatically generate config files:

```bash
python src/navigation/hparam_search.py Go1NavigationEnv \
    --strategy bayesian \
    --num-samples 50 \
    --export-best-config src/navigation/configs/best_trial.py
```

This creates a ready-to-use config file with the optimal hyperparameters.

## Troubleshooting

### Common Issues

**Memory errors**:
- Reduce `num_envs` in search space
- Use shorter `episode_length`
- Limit concurrent trials

**Slow convergence**:
- Increase `num_samples` for Bayesian optimization
- Check if search space is too broad
- Verify training is long enough to get stable rewards

**All trials failing**:
- Check locomotion checkpoint path
- Verify search space values are reasonable
- Test with known-good hyperparameters first

**Inconsistent results**:
- Increase number of evaluation episodes
- Use longer training (more timesteps)
- Check for environment randomness

### Performance Tips

1. **Use shorter training during search**: `--num-timesteps 5000000`
2. **Reduce evaluation frequency**: Modify `num_evals` in config
3. **Start with small search space**: 3-4 parameters max
4. **Monitor GPU utilization**: Ensure efficient resource usage
5. **Save intermediate results**: Use `--resume` for long searches

---

This documentation should serve as your complete guide to hyperparameter optimization for navigation training. Start with random search to understand your problem, then move to Bayesian optimization for efficient fine-tuning.