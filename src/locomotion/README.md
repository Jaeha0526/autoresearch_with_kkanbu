# Locomotion Training

> **Note**: This code is converted from the notebook in https://github.com/google-deepmind/mujoco_playground

A Python framework for training and evaluating locomotion policies using MuJoCo Playground. This repository converts the functionality from the original Jupyter notebook into a structured Python codebase with CLI interface.

## Features

- **Multi-environment support**: Train policies for quadrupedal (Go1, Spot, Barkour) and bipedal (Berkeley Humanoid, Unitree G1/H1) robots
- **PPO training**: Robust reinforcement learning with domain randomization
- **Comprehensive evaluation**: Detailed analysis with plotting and video generation FIXME: not implemented yet
- **Checkpointing**: Save and restore training progress

## Quick Start

### List Available Environments
```bash
python src/locomotion/main.py list-envs
```

### Train a Policy
```bash
# Train Go1 joystick policy
python src/locomotion/main.py train Go1JoystickFlatTerrain --num_timesteps 300_000_000

# Resume from checkpoint
python src/locomotion/main.py train Go1JoystickFlatTerrain --restore-from example_data/locomotion/Go1JoystickFlatTerrain_20250912_204715/checkpoints/000100270080

# Train with seed
python src/locomotion/main.py train Go1JoystickFlatTerrain --seed 2

# Train with custom config
python src/locomotion/main.py train Go1JoystickFlatTerrain --config configs/training_config.py
```
### 📊 Training Progress Monitoring

Training automatically saves **real-time progress** to organized directories:

#### Reward Graphs
- **Directory**: `data/locomotion/training/{env_name}_{timestamp}/`
- **Files**:
  - `training_progress.png` - Real-time reward graph (updates every evaluation)

#### Checkpoints
- **Directory**: `data/locomotion/training/checkpoints/{env_name}_{timestamp}/` (matches reward graph timestamp)
- **Files**: 
  - `{step_number}/` directories containing model parameters
  - `{step_number}/training_progress.json` - Complete training data including:
    - Environment and RL configuration
    - Reward progression (steps, rewards, standard deviations)
    - Timing information
    - Current metrics
    - Best metrics
    - Full evaluation metrics
- **Frequency**: Every evaluation interval (synced with reward graphs)

### Training Configuration Design

Three configs are defined in `configs/training_config.py`:

```python
# configs/training_config.py
ENV_CONFIG = config_dict.create(...)    # Environment parameters
RL_CONFIG = config_dict.create(...)     # PPO training parameters  
LOG_CONFIG = config_dict.create(...)    # Logging and checkpointing
```

1. The `RL_CONFIG` is passed directly to `brax.training.agents.ppo.train()` as keyword arguments. This allows the PPO trainer to receive all its hyperparameters (learning rate, batch size, network architecture, etc.) without any translation layer.

2. The `ENV_CONFIG` is passed directly to `registry.load(env_name, config=env_config)` from MuJoCo Playground. This creates the physics environment with the exact parameters needed (control timestep, episode length, reward scales, etc.).

### Evaluate a Policy

Evaluation uses configuration files to control all settings. The default config is `configs.evaluation_config`.

```bash
# Basic evaluation using default config (x_vel=1.0, episodes=10)
python src/locomotion/main.py evaluate example_data/locomotion/training/Go1JoystickFlatTerrain_20250915_031720/checkpoints/000100270080

# Evaluate with custom config (use module format without .py extension)
python src/locomotion/main.py evaluate checkpoint_path --config configs.my_eval_config
```

#### Configuration Settings

Edit `src/locomotion/configs/evaluation_config.py` to customize evaluation:

**EVAL_CONFIG settings:**
- `x_vel`: Forward velocity command (m/s) - default: 1.0
- `y_vel`: Lateral velocity command (m/s) - default: 0.0
- `yaw_vel`: Angular velocity command (rad/s) - default: 0.0
- `episodes`: Number of evaluation episodes - default: 10
- `save_video`: Save evaluation video - default: True
- `show_video`: Display video interactively - default: False
- `show_plots`: Show evaluation plots - default: True

**VIDEO_CONFIG settings:**
- `render_every`: Frame subsampling rate - default: 2
- `camera`: Camera view ("track", "side", "front") - default: "track"
- `width`: Video width in pixels - default: 640
- `height`: Video height in pixels - default: 480

Example custom config:
```python
# configs/fast_eval_config.py
EVAL_CONFIG = config_dict.create(
    x_vel=2.0,        # Faster forward speed
    y_vel=0.5,        # Add lateral movement
    yaw_vel=0.0,
    episodes=5,       # Fewer episodes for quick testing
    save_video=False, # Skip video for speed
    show_video=False,
    show_plots=True,
)
```

---

# Everything below has not been cleaned yet.

### Navigation Training and Evaluation

The navigation system uses hierarchical control where a high-level navigation policy sends velocity commands to a frozen locomotion policy.

#### Train Navigation Policy
```bash
# Train navigation policy (uses pre-trained locomotion model)
python main_navigation.py train --num_timesteps 300000
```

#### Evaluate Navigation Policy
```bash
# Quick evaluation (4 environments, 2 episodes each)
python main_navigation.py evaluate --num_envs 4 --num_episodes 2 --max_steps 100

# Full evaluation with plots (50 environments, 5 episodes, 500 steps)
python main_navigation.py evaluate --num_envs 50 --num_episodes 5 --max_steps 500 --save_plots

# Custom checkpoint evaluation
python main_navigation.py evaluate \
    --checkpoint examples/checkpoints/navigation_binary_20250902_081528/final \
    --num_envs 100 --num_episodes 10
```

**Evaluation Metrics:**
- **Success Rate**: Percentage of episodes reaching the goal (within 0.5m)
- **Path Efficiency**: Ratio of optimal path to actual path taken
- **Time to Goal**: Average steps needed to reach the goal
- **Success by Distance**: Performance breakdown by initial goal distance

**Current Performance (250 episodes):**
- Overall Success Rate: 64%
- Close goals (0-2m): 86% success
- Medium goals (2-4m): 63% success
- Far goals (4-6m): 32% success

#### Generate Navigation Videos
```bash
# Basic navigation video
python main_navigation.py video --type basic

# Video with information overlay (goal, distance, commands)
python main_navigation.py video --type info

# Video with wall visualization
python main_navigation.py video --type walls

# Custom output path
python main_navigation.py video --type info --output videos/my_navigation.mp4
```


## Project Structure

```
playground_test/
├── main.py                    # Main CLI for locomotion training
├── main_navigation.py         # CLI for navigation training/evaluation/video
├── setup.sh       # Environment setup with OSMesa/ffmpeg support
├── CLAUDE.md                  # Documentation for AI agents
├── project_history.md         # Project development history
│
├── src/
│   ├── locomotion_training/
│   │   ├── config/
│   │   │   └── config.py          # Configuration management
│   │   ├── training/
│   │   │   └── trainer.py         # PPO training logic
│   │   ├── evaluation/
│   │   │   └── evaluator.py       # Policy evaluation
│   │   ├── envs/
│   │   │   ├── go1_simple_navigation.py    # Basic navigation env
│   │   │   └── hierarchical_navigation_wrapper.py  # Hierarchical control
│   │   └── utils/
│   │       ├── plotting.py        # Real-time training plots
│   │       └── video.py           # MuJoCo video rendering
│   │
│   └── navigation_training/
│       ├── training/
│       │   └── train_hierarchical_binary_success.py  # Navigation training
│       ├── evaluation/
│       │   ├── navigation_evaluator.py              # Parallel evaluation system
│       │   ├── run_evaluation.py                     # Standalone evaluation script
│       │   ├── evaluate_navigation_final.py          # Basic evaluation
│       │   └── evaluate_navigation_hierarchical.py   # Video evaluation
│       ├── video_generation/
│       │   ├── generate_navigation_video_osmesa.py     # Basic video
│       │   ├── generate_navigation_video_with_info.py  # Info overlay
│       │   └── generate_navigation_video_with_walls.py # Wall visualization
│       ├── assets/
│       │   └── go1_navigation_with_physical_walls.xml  # MuJoCo scene
│       └── utils/
│
├── checkpoints/               # Saved model checkpoints
├── videos/                    # Generated evaluation videos
├── reward_graphs/             # Training progress plots
└── logs/                      # Training logs
```

## Usage Examples

### Training Examples

```bash
# Basic training (checkpointing enabled by default)
python main.py train Go1JoystickFlatTerrain

# Training with custom parameters
python main.py train Go1JoystickFlatTerrain \
    --timesteps 200000000 \
    --seed 42

# Training without checkpoints (for quick experiments)
python main.py train Go1JoystickFlatTerrain \
    --timesteps 1000000 --checkpoint-off

# Resume training from checkpoint
python main.py train Go1JoystickFlatTerrain \
    --restore-from checkpoints/Go1JoystickFlatTerrain_20241230_143000/50000000

# Train bipedal humanoid
python main.py train BerkeleyHumanoidJoystickFlatTerrain \
    --timesteps 200000000
```

### Evaluation Examples

```bash
# Basic evaluation
python main.py evaluate Go1JoystickFlatTerrain checkpoints/Go1JoystickFlatTerrain/100000000

# Evaluation with specific commands
python main.py evaluate Go1JoystickFlatTerrain checkpoints/Go1JoystickFlatTerrain/100000000 \
    --x-vel 1.5 --y-vel 0.5 --yaw-vel 1.0 \
    --episodes 20 --video-path custom_videos

# Command sequence evaluation with video
python main.py command-sequence Go1JoystickFlatTerrain checkpoints/Go1JoystickFlatTerrain/100000000 \
    --commands "0,0,0;1,0,0;1,0,1;0,1,0;-1,0,0" \
    --steps-per-command 300 --show-video

# Complex command sequence with custom video settings
python main.py command-sequence Go1JoystickFlatTerrain checkpoints/Go1JoystickFlatTerrain/100000000 \
    --commands "0,0,0;1.5,0,0;1.5,0.5,1.0;0,1,0;-1,0,0;0,0,3.14" \
    --steps-per-command 200 --camera track --width 1280 --height 720
```

### Configuration Management

```bash
# Create default training config
python main.py create-config Go1JoystickFlatTerrain train_config.json --type training

# Create default evaluation config
python main.py create-config Go1JoystickFlatTerrain eval_config.json --type eval

# Use custom config
python main.py train Go1JoystickFlatTerrain --config train_config.json
```

## Environment Details

### Quadrupedal Environments
- **Go1JoystickFlatTerrain**: Unitree Go1 with joystick control
- **Go1Handstand**: Unitree Go1 handstand policy
- **SpotJoystick**: Boston Dynamics Spot with joystick control
- **BarkourJoystick**: Google Barkour robot with joystick control

### Bipedal Environments
- **BerkeleyHumanoidJoystickFlatTerrain**: Berkeley Humanoid with joystick control
- **UnitreeG1Joystick**: Unitree G1 humanoid with joystick control
- **UnitreeH1Joystick**: Unitree H1 humanoid with joystick control

## Training Parameters

Key training parameters can be configured:

- **num_timesteps**: Total training steps (default: 200M for Go1, proven from original notebook)
- **num_envs**: Parallel environments (default: 8192)
- **learning_rate**: PPO learning rate (default: 3e-4)
- **batch_size**: Training batch size (default: 256)
- **episode_length**: Max episode length (default: 1000)

## Evaluation Metrics

The evaluation system provides comprehensive metrics:

- **Tracking errors**: How well the robot follows velocity commands
- **Power consumption**: Energy efficiency analysis
- **Gait analysis**: Foot swing patterns and contact states
- **Reward breakdown**: Individual reward component analysis
- **Action smoothness**: Policy stability metrics

## Video Generation

### Features (Matching Jupyter Notebook)
Evaluation automatically generates videos showing:
- Robot locomotion with command visualization
- Contact point indicators  
- Perturbation force visualization
- Joystick command overlays
- **Interactive video display** (like `media.show_video()` in notebook)
- **Command sequence videos** showing policy following different commands
- **Multiple camera angles** (track, side, front)
- **Custom video resolution** and quality

### Video Options
```bash
# Save video only (default)
--save-video --no-show-video

# Display video interactively (like notebook)
--show-video

# Both save and display
--save-video --show-video

# Custom camera angles
--camera track    # Follow robot (default)
--camera side     # Side view
--camera front    # Front view

# Custom resolution
--width 1920 --height 1080    # Full HD
--width 1280 --height 720     # HD
--width 640 --height 480      # Standard (default)
```

### Navigation System

The navigation system is organized under `src/navigation_training/` with a unified CLI interface (`main_navigation.py`):

#### Navigation CLI Commands and Arguments

##### Training Command
```bash
python main_navigation.py train [OPTIONS]

Options:
  --locomotion_checkpoint PATH  # Path to pre-trained locomotion model
                                # Default: examples/checkpoints/Go1JoystickFlatTerrain_20250630_224046/best
  --num_timesteps INT           # Number of training steps (default: 300000)
  --num_envs INT                # Parallel environments (default: 512)
  --learning_rate FLOAT         # PPO learning rate (default: 5e-4)
  --seed INT                    # Random seed (default: 42)

Example:
  python main_navigation.py train --num_timesteps 500000 --num_envs 1024
```

During training, the system tracks:
- **Goal reached %**: Percentage of timesteps where robot is within 0.5m of goal
- **Average distance**: Mean distance to goal across all environments
- **Success rate**: Estimated navigation success based on goal reaching
- **Total reward**: Combined reward for monitoring overall performance

##### Evaluation Command
```bash
python main_navigation.py evaluate [OPTIONS]

Options:
  --checkpoint PATH     # Path to navigation checkpoint to evaluate
                       # Default: examples/checkpoints/navigation_binary_20250902_081528/final
  --video              # Generate video during evaluation (flag)
  --num_episodes INT   # Number of evaluation episodes (default: 10)

Examples:
  python main_navigation.py evaluate                                # Basic evaluation
  python main_navigation.py evaluate --video --num_episodes 5       # With video
  python main_navigation.py evaluate --checkpoint path/to/model     # Custom checkpoint
```

##### Video Generation Command
```bash
python main_navigation.py video [OPTIONS]

Options:
  --type CHOICE        # Video type: basic, info, or walls (default: info)
                      # - basic: Simple navigation visualization
                      # - info: With text overlay (goal, distance, commands)
                      # - walls: With physical wall boundaries
  --checkpoint PATH    # Path to navigation checkpoint
                      # Default: examples/checkpoints/navigation_binary_20250902_081528/final
  --output PATH       # Output video file path
                      # Default: auto-generated as videos/{locomotion}_{navigation}_{type}.mp4

Examples:
  python main_navigation.py video --type basic                      # Basic video
  python main_navigation.py video --type info                       # With info overlay
  python main_navigation.py video --type walls                      # With wall visualization
  python main_navigation.py video --type info --output my_video.mp4 # Custom output
  python main_navigation.py video --checkpoint path/to/checkpoint   # Custom model
```

**Auto-naming Convention:**
When no output path is specified, videos are automatically named:
`{locomotion_model}_{navigation_model}_{video_type}.mp4`

Example: `Go1JoystickFlatTerrain_20250630_224046_navigation_binary_20250902_081528_info.mp4`

#### Video Features by Type

**Basic Video (`--type basic`):**
- Full MuJoCo 3D rendering of Go1 robot
- Robot navigating towards goals in 10x10m room
- Joystick command overlay
- Camera tracking the robot

**Info Overlay Video (`--type info`):**
All basic features plus:
- Goal position display
- Current robot position
- Distance to goal (real-time)
- Velocity commands (vx, vy, vyaw)
- Step counter and progress percentage
- Success indicator when goal reached

**Walls Visualization Video (`--type walls`):**
All info features plus:
- Physical red walls at ±4.5m boundaries
- Green goal marker with tall pole
- Wall collision detection
- Navigation around obstacles

#### Navigation Architecture

The navigation system uses a hierarchical approach:
- **Frozen locomotion policy**: Pre-trained base controller (in `examples/checkpoints/`)
- **Trainable navigation layer**: High-level goal-reaching policy
- **Success tracking**: Real metrics based on actual goal reaching

##### Improved Reward Design

The navigation system uses carefully balanced rewards to encourage proper goal-seeking behavior:

**Navigation Rewards (Updated for Better Learning):**
- `goal_reached`: +500 per timestep when within 0.5m of goal (5x increase)
- `goal_distance`: -2.0 × distance to goal (4x stronger gradient)
- `goal_progress`: +50.0 × distance_reduction (10x stronger progress reward)

**Locomotion Rewards (adjusted):**
- `stand_still`: -0.05 (minimal to not conflict with staying at goal)
- Other locomotion rewards: ~-10 to -15 total (joint costs, orientation, etc.)

**Key Balance:** Navigation rewards (500 for goal, 50 for progress) now significantly outweigh locomotion costs (10-15), ensuring the robot learns to navigate rather than stand still.

This reward structure ensures:
- Strong incentive to move toward goals (progress reward beats locomotion costs)
- Powerful gradient toward goal proximity
- Massive reward for reaching and staying at goal
- Navigation objectives dominate over locomotion penalties

The GIF will show:
- Robot trajectory (blue line)
- Robot position (red dot)  
- Goal location (green star)
- Room boundaries
- Real-time distance to goal

### Navigation System Architecture

#### Hierarchical Control Design

The navigation system uses a two-level hierarchical architecture:

**Level 1: Locomotion Policy (Frozen)**
- Pre-trained PPO policy for low-level joint control
- Input: 48D observation (IMU, joint states, commands)
- Output: 12D joint actions (position targets)
- ~500k parameters, trained for 100M+ steps
- Handles balance, gait, and velocity tracking

**Level 2: Navigation Policy (Trainable)**
- High-level goal-reaching policy
- Input: 10D observation (robot position, goal position, velocity)
- Output: 3D velocity commands (vx, vy, vyaw)
- ~9k parameters, trains in 3-5 minutes
- Learns goal-seeking behavior and obstacle avoidance

#### Navigation with Walls

```bash
# Note: Physical walls training script to be implemented
# The environment exists at: src/locomotion_training/envs/go1_navigation_with_walls.py

# The wall environment would use:
# - Same hierarchical architecture (frozen locomotion + trainable navigation)
# - Virtual wall boundaries at ±5m with collision penalties
# - Similar reward structure with additional wall avoidance terms
# - Progress tracking toward goals while avoiding obstacles
```

#### Key Features
- **10x10m room** with virtual walls at ±5m boundaries
- **Hierarchical architecture**: Separates locomotion from navigation
- **100% success rate** achieved in ~3 minutes of training
- **Wall collision detection** using proximity-based penalties
- **Compatible with Brax training pipeline** after compatibility fixes

#### Generated Checkpoints
```
checkpoints/navigation_physical_walls_YYYYMMDD_HHMMSS/
├── final/                          # Final trained model
└── best/                           # Best performing checkpoint
```

### Environment Setup Script

The `setup.sh` script provides multiple modes for different use cases:

```bash
./setup.sh [MODE]

Modes:
  full       # Complete setup with all dependencies (default)
  activate   # Quick activation of environment variables
  cuda       # Set up CUDA 12 for GPU usage
  video      # Set up for video generation (includes OSMesa/ffmpeg)
  help       # Show help message

Examples:
  ./setup.sh              # First-time setup
  ./setup.sh activate     # Quick environment activation
  ./setup.sh video        # Prepare for video generation
```

**Video Mode Features:**
- Automatically installs OSMesa for headless rendering
- Installs ffmpeg for video encoding
- Creates mujoco_menagerie symlinks for compatibility
- Sets MUJOCO_GL=osmesa environment variable
- Tests video generation capability

### Headless Video Generation

For SSH/headless environments, the setup script automatically handles dependencies: 

**Automatic Installation (via setup script):**
```bash
./setup.sh video  # Installs OSMesa and ffmpeg automatically
```

**Manual Installation (if needed):**
```bash
apt update
apt install -y libosmesa6-dev ffmpeg
```

**Without root access:**
- Use Google Colab (has graphics libraries pre-installed)
- Use Docker containers with graphics libraries
- Ask system administrator to install the libraries
- Run evaluation without video: `--no-video`

#### Check Video Generation Support
```bash
# Check if graphics libraries are available
ldconfig -p | grep -E "libegl|libGL|libOSMesa"

# If libraries are found, you can generate videos
# If not, you'll need to install them or use alternatives
```

#### Usage in Headless Environment
```bash
# Set MuJoCo to use OSMesa backend for headless rendering
export MUJOCO_GL=osmesa

# Evaluate with video generation
python main.py evaluate Go1JoystickFlatTerrain checkpoints/Go1JoystickFlatTerrain/best --episodes 5

# The video will be saved to videos/ directory
ls videos/

# If video generation fails, run without video
python main.py evaluate Go1JoystickFlatTerrain checkpoints/Go1JoystickFlatTerrain/best --episodes 5 --no-video
```

#### Troubleshooting Video Generation
1. **"No OpenGL context"**: Ensure graphics libraries are installed
2. **"MUJOCO_GL not set"**: Export `MUJOCO_GL=osmesa`
3. **Empty videos directory**: Check evaluation logs for errors
4. **Video quality issues**: Adjust `--width` and `--height` parameters

#### Environment Variables
```bash
# For headless systems (SSH, Docker, etc.)
export MUJOCO_GL=osmesa

# For systems with display (optional)
export MUJOCO_GL=glfw  # or leave unset
```

### Command Sequence Videos
Create videos showing the robot following different velocity commands:
```bash
# Show robot adapting to different commands
python main.py command-sequence Go1JoystickFlatTerrain checkpoint.pkl \
    --commands "0,0,0;1,0,0;0,1,0;0,0,1.57;-1,0,0" \
    --show-video --camera track
```

## Advanced Usage

### Custom Environment Configuration

```python
# Modify environment parameters
custom_config = {
    'energy_termination_threshold': 400,
    'reward_config.energy': -0.003,
    'reward_config.dof_acc': -2.5e-7,
}

# Use in training
trainer.train(custom_env_config=custom_config)
```

### Programmatic API

```python
from src.locomotion_training.training.trainer import LocomotionTrainer
from src.locomotion_training.evaluation.evaluator import LocomotionEvaluator
from src.locomotion_training.config.config import TrainingConfig

# Setup training
config = TrainingConfig(env_name='Go1JoystickFlatTerrain')
trainer = LocomotionTrainer(config)
make_inference_fn, params, metrics = trainer.train()

# Evaluate
eval_config = EvalConfig(env_name='Go1JoystickFlatTerrain')
evaluator = LocomotionEvaluator(eval_config)
results = evaluator.evaluate_policy(make_inference_fn, params)
```

## Troubleshooting

### Common Issues

1. **Setup Script Timeout**: If `./setup.sh` hangs during verification, the installation is likely complete. Press Ctrl+C and test with:
   ```bash
   source venv/bin/activate
   python main.py list-envs
   ```

2. **GPU Memory Issues**: Reduce `num_envs` or `batch_size`
3. **Training Instability**: Adjust learning rate or use different seed
4. **Evaluation Errors**: Ensure checkpoint path is correct
5. **Video Generation Fails**: Check OpenGL/MuJoCo rendering setup

### GPU Requirements

Training requires GPU acceleration. Make sure you have:
- CUDA-compatible GPU
- Proper JAX installation with GPU support
- Sufficient GPU memory (8GB+ recommended)

## Performance Tips

- Use larger `num_envs` for faster training on high-memory GPUs
- Adjust `render_every` in evaluation to balance quality vs. speed
- Use checkpointing for long training runs
- Monitor training progress with real-time plotting

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

This project is licensed under the Apache License 2.0 - see the original MuJoCo Playground license for details.

## Acknowledgments

- Based on the MuJoCo Playground locomotion notebook: [locomotion.ipynb](https://github.com/google-deepmind/mujoco_playground/blob/main/learning/notebooks/locomotion.ipynb)
- Original repository: [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground)
- Uses Brax for reinforcement learning
- Built on MuJoCo physics simulation
- Inspired by sim-to-real robotics research
