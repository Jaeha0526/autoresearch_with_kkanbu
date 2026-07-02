# Offline RL for Forest Navigation

Learn navigation policies from expert demonstrations without environment interaction during training.

## Algorithm Overview

| Algorithm | Approach | Best Success Rate |
|-----------|----------|-------------------|
| **IQL** | Pure offline RL (no BC) | **85.67%** |
| **BC (baseline)** | Pure imitation | **93%** |

### When to Use Which?

- **BC (Behavioral Cloning)**: Best for high-quality expert data. Simplest, fastest, highest performance.
- **IQL**: Pure RL approach that can potentially improve on expert. Uses Advantage Weighted Regression (AWR) for policy extraction.

---

## Quick Start

```bash
# Activate environment
source activate.sh

# Train IQL (assumes trajectory dataset already exists, see Data Generation)
python src/navigation/training/offline_rl/train_offline_rl.py \
  data/navigation/demonstrations/forest/a_star/expert_10k_astar_trajectories.hdf5 \
  --reward-type path_following \
  --num-steps 3000000

# Evaluate trained policy
python src/navigation/training/offline_rl/eval_offline_rl.py \
  data/navigation/training/offline_rl/iql/iql_TIMESTAMP/checkpoints/best \
  example_data/locomotion/training/Go1JoystickFlatTerrain_20251013_204628/checkpoints/000100270080 \
  --parallel \
  --num-episodes 300 \
  --max-steps 6000
```

---

## Data Generation

IQL trains on trajectory data (A* planned waypoints). This is a **3-step process**:

### Step 1: Generate A* Scenarios

Generate scenarios with A* path planning (CPU, ~5-10 min for 10k):

```bash
python src/navigation/imitation/forest/generate_scenarios_parallel.py \
  --num-scenarios 10000 \
  --output data/navigation/planning/expert_10k_astar_inf1.5m_walls.pkl \
  --num-workers 16 \
  --obstacle-inflation 1.5
```

**Output:** PKL file with (spawn, goal, obstacles, planned_waypoints) for each scenario.

### Step 2: Collect Demonstrations

Execute the planned paths to collect observations (GPU, ~2-3 min):

```bash
python src/navigation/imitation/forest/collect_demos_vmap.py \
  data/navigation/planning/expert_10k_astar_inf1.5m_walls.pkl \
  --num-episodes 10000 \
  --max-steps 2000 \
  --output data/navigation/demonstrations/forest/a_star/expert_10k_inf1.5m_walls.hdf5
```

**Output:** HDF5 file with observations, actions, and episode structure.

### Step 3: Create Trajectory Dataset

Merge PKL waypoints with HDF5 observations to create trajectory targets:

```bash
python src/navigation/training/offline_rl/utils/create_astar_trajectory_dataset.py \
  --pkl-path data/navigation/planning/expert_10k_astar_inf1.5m_walls.pkl \
  --hdf5-path data/navigation/demonstrations/forest/a_star/expert_10k_inf1.5m_walls.hdf5 \
  --output data/navigation/demonstrations/forest/a_star/expert_10k_astar_trajectories.hdf5 \
  --horizon 10
```

**Output:** HDF5 with observations + A* planned trajectory targets (robot-relative waypoints).

### Verify Dataset Contents

```bash
python -c "import h5py; f = h5py.File('data.hdf5', 'r'); print(list(f.keys()))"
# Expected: ['observations', 'trajectories', 'episode_starts']
```

---

## IQL (Implicit Q-Learning)

### What is IQL?

IQL is a **pure offline RL** algorithm - it does NOT use behavioral cloning. Instead:
1. **Value Learning**: Uses expectile regression to estimate value function without querying out-of-distribution (OOD) actions
2. **Policy Extraction**: Uses Advantage Weighted Regression (AWR) to extract policy from learned values

```
IQL has NO behavioral cloning component - it's pure RL!
AWR extracts policy by: weights = exp(β × advantage)
```

### Key Insight

Traditional offline RL struggles because it needs to evaluate Q(s, a) for actions the agent might take, but those actions might be out-of-distribution. IQL avoids this by:
- Learning V(s) via **expectile regression** (focuses on high-value outcomes)
- Computing advantage A = Q - V using only in-distribution (s, a) pairs
- Extracting policy via AWR (no explicit BC term)

### IQL Training

```bash
python src/navigation/training/offline_rl/train_offline_rl.py \
  data/navigation/demonstrations/forest/a_star/expert_10k_astar_trajectories.hdf5 \
  --reward-type path_following \
  --expectile 0.7 \
  --temperature 3.0 \
  --num-steps 3000000 \
  --steps-per-update 100
```

### IQL Hyperparameters

#### Core IQL Parameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `--expectile` | 0.7 | 0.5-0.9 | Expectile τ for value learning |
| `--temperature` | 3.0 | 1.0-10.0 | AWR temperature β for policy extraction |
| `--discount` | 0.99 | 0.9-0.999 | Discount factor γ |

#### Expectile (τ) - Value Function Optimism

Controls how optimistic the value function is about future outcomes.

```
τ = 0.5  →  Median value (equal weight to all outcomes)
τ = 0.7  →  Optimistic (focuses on better-than-average outcomes)
τ = 0.9  →  Very optimistic (focuses on top 10% outcomes)
```

**Effect on learning:**
- **Higher τ (0.7-0.9)**: Value function estimates what good actions achieve, not average actions. Helps distinguish good from bad actions.
- **Lower τ (0.5-0.6)**: More conservative, may underestimate good actions.

**Recommendation**: Start with `0.7`. Increase to `0.8-0.9` if policy is too conservative.

#### Temperature (β) - Policy Sharpness

Controls how sharply the policy favors high-advantage actions in AWR (Advantage Weighted Regression).

```
Policy weight = exp(β × advantage)

β = 1.0  →  Soft preference (explores more)
β = 3.0  →  Moderate preference (balanced)
β = 10.0 →  Sharp preference (exploits high-advantage actions)
```

**Effect on learning:**
- **Higher β**: Policy strongly prefers actions with positive advantage. Can lead to mode-seeking behavior.
- **Lower β**: Policy is more uniform, explores more actions. May not exploit good actions enough.

**Recommendation**: Start with `3.0`. Increase if policy outputs constant actions.

#### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--num-steps` | 100000 | Total training steps (use 3M+ for good performance) |
| `--batch-size` | 256 | Batch size for training |
| `--learning-rate` | 3e-4 | Learning rate for all networks |
| `--steps-per-update` | 100 | Batch prefetch size (higher = faster training) |

#### Learning Rate Scheduling

Learning rate scheduling can improve training stability and final performance by adjusting the learning rate during training.

**Available Schedules:**

| Schedule | Behavior | Best For |
|----------|----------|----------|
| `constant` | Fixed LR throughout | Quick experiments, baseline |
| `cosine` | Smooth decay following cosine curve | Long training runs |
| `linear` | Linear decay to minimum | Moderate training |

```
constant:  ████████████████████████  (flat line)
linear:    ████████████▄▄▄▄▄▄▄▄▄▄▄▄  (straight decline)
cosine:    ████████████████▄▄▄▄▃▃▂▁  (slow start, fast middle, slow end)
```

**Schedule Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--lr-schedule` | constant | Schedule type |
| `--warmup-steps` | 0 | Steps to linearly ramp up LR from 0 to peak |
| `--min-lr-ratio` | 0.01 | Final LR = `learning_rate × min_lr_ratio` |

**Warmup Explained:**

Warmup prevents unstable early training by starting with very small LR and gradually increasing:

```
With warmup_steps=1000:
Step    0: LR = 0
Step  500: LR = 0.5 × learning_rate
Step 1000: LR = learning_rate (peak)
Step 1000+: Schedule takes over (decay begins)
```

**Recommendations:**

1. **Just starting out?** Use `constant` (default). It's simple and works well.

2. **Training for 1M+ steps?** Try cosine with warmup:
   ```bash
   --lr-schedule cosine --warmup-steps 1000 --min-lr-ratio 0.01
   ```

3. **Training is unstable early on?** Add warmup:
   ```bash
   --warmup-steps 1000
   ```

4. **Not sure how long to train?** Use `constant` with early stopping - it will stop when validation loss plateaus.

**Example: 3M step training with cosine schedule:**
```bash
python src/navigation/training/offline_rl/train_offline_rl.py \
  data/expert.hdf5 \
  --learning-rate 3e-4 \
  --lr-schedule cosine \
  --warmup-steps 5000 \
  --min-lr-ratio 0.01 \
  --num-steps 3000000
```

This starts at LR=0, warms up to 3e-4 over 5000 steps, then decays to 3e-6 by step 3M.

#### Early Stopping

Early stopping prevents overfitting and saves time by stopping training when the model stops improving.

**How It Works:**

```
1. Track best validation loss seen so far
2. At each evaluation, check: did val_loss improve by at least min_improvement?
3. If yes: reset patience counter, save new best checkpoint
4. If no: increment patience counter
5. If patience counter reaches limit: stop training
```

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--patience` | 20 | Number of evaluations without improvement before stopping |
| `--min-improvement` | 0.001 | Minimum relative improvement required (0.1%) |
| `--no-early-stopping` | false | Disable early stopping entirely |

**Understanding Patience:**

With default `eval_frequency=500` and `patience=20`:
- Evaluation happens every 500 steps
- Early stopping triggers after 20 × 500 = 10,000 steps without improvement

```
Example timeline:
Step  5000: val_loss=0.050 (best!) patience=0
Step  5500: val_loss=0.049 (improved 2%) patience=0, new best!
Step  6000: val_loss=0.051 (worse) patience=1
Step  6500: val_loss=0.052 (worse) patience=2
...
Step 15500: val_loss=0.055 (worse) patience=20 → STOP
```

**Understanding min_improvement:**

Prevents stopping due to tiny fluctuations:

```
min_improvement = 0.001 means:
  Current best: 0.050
  New loss must be < 0.050 × (1 - 0.001) = 0.04995 to count as improvement
  Loss of 0.04999 does NOT count (only 0.002% better)
  Loss of 0.04990 DOES count (0.2% better)
```

**Recommendations:**

1. **Default settings work well** for most cases. Start with defaults.

2. **Long training runs (3M+ steps)?** Increase patience:
   ```bash
   --patience 75 --eval-freq 10000
   ```
   This checks every 10K steps, stops after 750K steps without improvement.
   Based on empirical analysis, the largest gap between improvements in successful
   IQL runs was ~613K steps, so 750K provides adequate margin.

3. **Want to train to completion?** Disable early stopping:
   ```bash
   --no-early-stopping --num-steps 3000000
   ```

4. **Model fluctuates a lot?** Increase min_improvement:
   ```bash
   --min-improvement 0.01  # Require 1% improvement
   ```

5. **Quick experiments?** Use aggressive early stopping:
   ```bash
   --patience 10 --eval-freq 500
   ```
   Stops after 5K steps without improvement.

**Note:** Early stopping saves the best checkpoint automatically. Even if training continues past the optimum, the best model is preserved.

### Empirical Early Stopping Guidelines

Based on analysis of successful IQL training runs, here are recommended settings for different training durations:

| Target Max Steps | patience | eval_freq | Result |
|------------------|----------|-----------|--------|
| 10,000 | 20 | 500 | Quick experiments |
| 100,000 | 20 | 5,000 | Standard training |
| 500,000 | 50 | 10,000 | Long training |
| 750,000 | 75 | 10,000 | Recommended for IQL |
| 1,000,000 | 100 | 10,000 | Very long training |

**Formula:** `max_steps_without_improvement = patience × eval_frequency`

**Analysis from IQL training run (4.2M steps, 85.67% success):**
- 39 improvements occurred throughout training
- Largest gap between improvements: 613,000 steps
- 95th percentile gap: ~450,000 steps

**Recommendation for IQL:**
```bash
# For full training (may run 4M+ steps if improving)
python train_offline_rl.py data.hdf5 --patience 75 --eval-freq 10000

# This stops after 750k steps without improvement
# Would capture 95%+ of natural improvement patterns
```

### IQL Results (Best Configuration)

```
Dataset: expert_10k_astar_trajectories.hdf5
Reward: path_following
Training Steps: 3,000,000+
Eval: 300 episodes, 6000 max steps, seed 311

Success Rate: 85.67%
Collision Rate: 6.33%
Timeout Rate: 7.00%
Avg Steps to Goal: 1244
```

**Key findings**:
- IQL achieves ~92% of BC performance (85.67% vs 93%) with proper training
- Longer max_steps (6000 vs 3000) significantly improves success rate (timeouts reduced from 17% to 7%)
- Proper reward scaling and hyperparameter tuning are critical

---

## Reward Design

Since HDF5 datasets contain only (observations, actions) without rewards, rewards are computed from observations during training. The reward design is critical for IQL performance.

### Available Reward Types

| Reward Type | Components | Use Case |
|-------------|------------|----------|
| `path_following` | proximity + progress + goal | **Recommended** for trajectory mode |
| `combined` | goal + progress + collision | General purpose |
| `sparse` | goal only | Simple baseline |
| `dense` | progress only | Dense shaping |

### Recommended: `path_following` Reward

```bash
--reward-type path_following
```

This is the recommended reward for trajectory-based IQL training:

```python
reward = proximity_reward      # exp(-dist_to_waypoint) * 5.0
       + progress_reward       # (prev_dist - curr_dist) * 0.5
       + sparse_goal_reward    # +10.0 at goal
       # NO collision penalty (see below)
```

**Reward components:**
- **Proximity reward**: Encourages staying close to A* waypoints
  - At waypoint: `5.0 * exp(0) = 5.0`
  - At 0.5m off path: `5.0 * exp(-0.5) = 3.0`
  - At 2.0m off path: `5.0 * exp(-2.0) = 0.7`
- **Progress reward**: Positive when moving toward goal
- **Goal reward**: Sparse +10 bonus at goal

### Why No Collision Penalty?

Collision penalty is **disabled by default** (`penalty=0.0`) because:

1. **Success-only data**: Expert demonstrations contain only successful episodes with no actual collisions to learn from. A collision penalty provides zero learning signal.

2. **Implicit learning**: Obstacle avoidance is learned implicitly by imitating expert actions (which already avoided obstacles), not through explicit reward signal.

**LIDAR format note**: The LIDAR uses inverted normalization where `1.0 = close (0m)` and `0.0 = far (max_range)`. The collision detection logic correctly uses `max_lidar > threshold` to detect nearby obstacles.

To enable collision penalty in the future (e.g., with mixed success/failure data):
```bash
python train_offline_rl.py data.hdf5 --collision-penalty -1.0 --lidar-threshold 0.95
```

### Reward Scaling Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--proximity-scale` | 5.0 | Weight for path proximity reward |
| `--waypoint-index` | 0 | Which waypoint to track (0 = first) |

### Observation Format

The reward computation uses the forest navigation observation format (70D):

```
[0:2]   goal_direction      # Unit vector toward goal
[2]     normalized_distance # distance / room_diagonal
[3:5]   robot_pos           # Robot (x, y) position
[5]     robot_heading       # Robot yaw angle
[6:70]  lidar_scans         # 64 distance readings
```

---

## Understanding the Training Losses

IQL trains three neural networks simultaneously. Understanding what each loss measures helps you diagnose training problems.

### The Three Networks in IQL

```
┌─────────────────────────────────────────────────────────────────┐
│                        IQL Architecture                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Q-Network (Critic)          V-Network (Value)                │
│   ─────────────────          ──────────────────                │
│   "How good is this          "How good is this                 │
│    specific action?"          state in general?"               │
│                                                                 │
│   Input: state + action       Input: state only                │
│   Output: Q(s,a)              Output: V(s)                     │
│                                                                 │
│                    ↓                    ↓                       │
│                    └────────┬───────────┘                       │
│                             │                                   │
│                      Advantage = Q - V                          │
│                      "Is this action better                     │
│                       than average?"                            │
│                             │                                   │
│                             ↓                                   │
│                      Policy (Actor)                             │
│                      ──────────────                             │
│                      "Which action                              │
│                       should I take?"                           │
│                                                                 │
│                      Input: state                               │
│                      Output: action                             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Validation Loss (Most Important!)

**What it measures**: How closely the policy mimics expert actions.

```
validation_loss = MSE(policy(observation), expert_action)
```

**Intuition**: If the expert moved forward at 0.5 m/s and the policy outputs 0.3 m/s, that's an error of 0.2. The validation loss is the average squared error across many such comparisons.

**Why it matters**:
- This is what early stopping monitors
- Lower = policy behaves more like the expert
- **This is the primary metric for model quality**

**Typical values**:
```
val_loss > 0.1    →  Policy very different from expert (bad)
val_loss ~ 0.01   →  Policy roughly matches expert (okay)
val_loss < 0.001  →  Policy closely matches expert (good)
```

**What to look for**:
- Should decrease over training
- If it plateaus early, try: higher learning rate, more training steps
- If it increases, the model is overfitting (early stopping will catch this)

### Critic Loss (Q Loss)

**What it measures**: How well the Q-network predicts cumulative future rewards.

```
Q(s, a) should equal: immediate_reward + discounted_future_rewards
```

**Intuition**: Imagine you're at a state and take an action. The Q-network tries to predict "how much total reward will I get from here until the episode ends?" The critic loss measures how wrong these predictions are.

**Example**:
```
Robot is 5m from goal, takes action "move forward"
Q-network predicts: Q = 8.5 (expecting ~8.5 reward from here)
Actual outcome: reward=0.5 (progress) + γ×V(next_state)=8.2 → target=8.7
Critic loss contribution: (8.5 - 8.7)² = 0.04
```

**Why it matters**:
- Accurate Q values → accurate advantages → good policy updates
- High critic loss → Q-network is confused about action values

**What to look for**:
- Should generally decrease over training
- Some fluctuation is normal
- Very high values (>10) may indicate reward scaling issues

### Value Loss (V Loss)

**What it measures**: How well the V-network estimates state values using expectile regression.

**Intuition**: The V-network learns "how good is this state?" But instead of learning the average outcome, it learns an **optimistic** estimate (controlled by τ).

```
If τ = 0.7:
  V(s) ≈ "What reward do good actions achieve from state s?"
  (Focuses on 70th percentile outcomes, not average)
```

**Why expectile regression?**
- Normal regression: V(s) = average of all Q(s,a) values
- Expectile regression: V(s) = weighted toward higher Q(s,a) values
- This helps IQL focus on good actions without querying out-of-distribution actions

**What to look for**:
- Should stabilize over training
- Magnitude depends on reward scale

### Actor Loss (Policy Loss)

**What it measures**: How well the policy selects high-advantage actions.

**Intuition**: The advantage tells us "is this action better than average?"
```
advantage = Q(s, a) - V(s)

advantage > 0  →  This action is BETTER than average
advantage < 0  →  This action is WORSE than average
advantage = 0  →  This action is exactly average
```

The actor loss uses **Advantage Weighted Regression (AWR)**:
```
weight = exp(β × advantage)

If advantage = +1 and β = 3:  weight = exp(3) = 20.1  (strongly encourage)
If advantage =  0 and β = 3:  weight = exp(0) = 1.0   (neutral)
If advantage = -1 and β = 3:  weight = exp(-3) = 0.05 (strongly discourage)
```

**What to look for**:
- Should generally decrease
- If stuck at high value, policy isn't learning to prefer good actions
- Try adjusting temperature (β)

### Loss Trends: What's Normal?

**Healthy training looks like**:
```
Step      Val Loss    Critic Loss    Value Loss    Actor Loss
────────────────────────────────────────────────────────────────
1000      0.0500      5.2000         2.1000        1.5000
10000     0.0120      1.8000         0.9000        0.8000
50000     0.0045      0.5000         0.3000        0.4000
100000    0.0032      0.3500         0.2500        0.3500
```
All losses decreasing, validation loss getting small.

**Warning signs**:

| Pattern | Possible Cause | Solution |
|---------|----------------|----------|
| Val loss increases after initial drop | Overfitting | Enable early stopping |
| Critic loss very high (>100) | Reward scale too large | Check reward function |
| Actor loss stuck | Temperature too low | Increase `--temperature` |
| All losses NaN | Learning rate too high | Reduce `--learning-rate` |
| Val loss plateaus early | Underfitting | More steps, higher LR |

---

## Performance Optimization

### Batch Prefetching (`--steps-per-update`)

Training can be slow due to Python loop overhead. Use batch prefetching:

```bash
python src/navigation/training/offline_rl/train_offline_rl.py \
  data/expert.hdf5 \
  --steps-per-update 100
```

### Parallel Evaluation

Evaluate 100+ episodes in parallel for 10x speedup:

```bash
python src/navigation/training/offline_rl/eval_offline_rl.py \
  checkpoint_path \
  locomotion_checkpoint \
  --parallel \
  --batch-size 100 \
  --num-episodes 300
```

---

## Evaluation CLI

### Basic Usage

```bash
python src/navigation/training/offline_rl/eval_offline_rl.py \
  <checkpoint_path> \
  <locomotion_checkpoint> \
  --num-episodes 300 \
  --max-steps 6000
```

### Evaluation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `checkpoint_path` | Required | Path to trained IQL checkpoint |
| `--locomotion, -l` | `example_data/locomotion/...` | Path to locomotion policy checkpoint (has default) |
| `--num-episodes` | 100 | Number of evaluation episodes |
| `--max-steps` | 3000 | Maximum steps per episode (use 6000 for better results) |
| `--seed` | 311 | Random seed (311 for eval, 42 is for training) |
| `--parallel/--sequential` | `--parallel` | Use parallel evaluation (10x faster) |
| `-B, --batch-size` | 32 | Batch size for parallel evaluation |
| `--plots/--no-plots` | `--plots` | Generate evaluation plots |
| `--num-plot-episodes` | 10 | Number of individual episodes to plot |

### Recommended Evaluation Command

```bash
python src/navigation/training/offline_rl/eval_offline_rl.py \
  data/navigation/training/offline_rl/iql/iql_TIMESTAMP/checkpoints/best \
  example_data/locomotion/training/Go1JoystickFlatTerrain_20251013_204628/checkpoints/000100270080 \
  --parallel \
  --num-episodes 300 \
  --max-steps 6000
```

### How Evaluation Works

The evaluation script loads the trained IQL policy and runs it in the forest navigation environment with hierarchical control:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Evaluation Pipeline                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Forest Environment                                                          │
│  ─────────────────                                                          │
│       │                                                                      │
│       ▼                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │ Observation (70D)                                                    │    │
│  │ [goal_dir(2), distance(1), position(2), heading(1), LIDAR(64)]      │    │
│  │                                            ▲                         │    │
│  │                                            │                         │    │
│  │                               64 rays sensing obstacles              │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│       │                                                                      │
│       ▼                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │ Trained IQL Policy                                                   │    │
│  │                                                                      │    │
│  │   obs (70D) ───► [256,256] MLP ───► velocity commands (3D)          │    │
│  │                                      [vx, vy, vyaw]                  │    │
│  │                                                                      │    │
│  │   Uses LIDAR to: avoid obstacles, navigate around trees             │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│       │                                                                      │
│       ▼                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │ HierarchicalNavigationWrapper                                        │    │
│  │                                                                      │    │
│  │   velocity (3D) ───► locomotion observation (48D)                   │    │
│  │                       [IMU, joint states, velocity commands]         │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│       │                                                                      │
│       ▼                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │ Frozen Locomotion Policy (pre-trained)                               │    │
│  │                                                                      │    │
│  │   loco_obs (48D) ───► [MLP] ───► joint commands (12D)               │    │
│  │                                   [3 joints × 4 legs]                │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│       │                                                                      │
│       ▼                                                                      │
│  Robot executes joint commands, environment steps forward                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Key points:**

1. **LIDAR is available**: The 70D observation includes 64 LIDAR rays that sense obstacles. However, since collision penalty is disabled, obstacle avoidance is learned implicitly by imitating expert actions (which avoided obstacles), not through explicit reward signal.

2. **Hierarchical control**: The IQL policy outputs high-level velocity commands, not joint actions. The frozen locomotion policy (trained separately) converts these to leg movements.

3. **End-to-end evaluation**: The evaluation runs the full pipeline - from LIDAR observations through both policies to robot movement.

### Important Notes

- **Use seed 311** for evaluation (default). Seed 42 is reserved for training.
- **Use max-steps 6000** for accurate results. With 3000 steps, many episodes timeout that would otherwise succeed.
- Results are saved to `data/navigation/offline_rl/evaluation/`

---

## Output Structure

### Training Output

```
data/navigation/training/offline_rl/iql/iql_{timestamp}/
├── training_progress.png      # Loss curves
├── training_summary.json      # Config and results
└── checkpoints/
    ├── best/                  # Best validation loss
    │   ├── params             # Model parameters (Orbax)
    │   └── metadata.json      # Checkpoint metadata
    └── step_{N}/              # Periodic checkpoints
```

### Evaluation Output

```
data/navigation/offline_rl/evaluation/iql_eval_{timestamp}/
├── evaluation_results.json     # Metrics and configuration
└── plots/
    ├── trajectory_heatmap.png
    ├── success_by_distance.png
    ├── time_distribution.png
    ├── command_distributions.png
    ├── collision_analysis.png
    └── individual_episodes/
        ├── episode_001.png
        └── ... (10 random episodes)
```

---

## Troubleshooting

### IQL getting ~0% success rate?

1. **Check reward type**: Use `--reward-type path_following`
2. **Check training steps**: Need 3M+ steps for good performance
3. **Check collision penalty**: Should NOT have collision penalty

### Training too slow?

- Use `--steps-per-update 100` or higher
- Use smaller `--eval-frequency` (e.g., 50000 instead of 10000)

### Policy outputs constant actions?

- Increase `--temperature` (AWR)
- Try different learning rate: `--learning-rate 1e-4`

---

## File Structure

```
src/navigation/training/offline_rl/
├── train_offline_rl.py              # CLI entry point
├── eval_offline_rl.py               # Evaluation script
├── trainers/
│   ├── base_offline_rl_trainer.py   # Shared infrastructure
│   └── iql_trainer.py               # IQL implementation
├── buffers/
│   └── offline_replay_buffer.py     # HDF5 data loading
├── utils/
│   ├── create_astar_trajectory_dataset.py  # Step 3: Create trajectory dataset
│   ├── reward_computation.py        # Reward functions
│   └── evaluation_plots.py          # Plot generation
└── README.md                        # This file

# Related data generation scripts (in src/navigation/imitation/forest/):
# ├── generate_scenarios_parallel.py  # Step 1: Generate A* scenarios
# └── collect_demos_vmap.py           # Step 2: Collect demonstrations
```

---

## References

**IQL**: Kostrikov, I., Nair, A., & Levine, S. (2021). Offline Reinforcement Learning with Implicit Q-Learning. ICLR 2022.

**Key insight**: IQL avoids OOD action evaluation entirely by using expectile regression, making it robust for offline settings.
