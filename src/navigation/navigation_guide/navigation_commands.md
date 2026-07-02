# Navigation Training and Evaluation Commands

This guide provides all commands for the unified navigation system using `main_navigation.py`.

## Prerequisites

Before running any commands, ensure you have:
1. Activated the virtual environment: `source venv/bin/activate`
2. Set up the environment: `./setup_environment.sh activate`

## 1. Navigation Training

### About the Locomotion Model
Navigation training builds on top of a pre-trained locomotion model that provides low-level walking control. The default model is located at:
```
examples/checkpoints/Go1JoystickFlatTerrain_20250630_224046/best
```

This locomotion model:
- Handles joint-level control (12 motors)
- Responds to velocity commands (x, y, yaw)
- Remains frozen during navigation training
- Was pre-trained for robust walking on flat terrain

### Quick Training
For a quick test with default settings:
```bash
python main_navigation.py train
```
*Note: Uses the default locomotion model from examples/checkpoints*

### Standard Training
For standard training with 300,000 timesteps (achieves 100% success in 3-4 minutes):
```bash
python main_navigation.py train --num_timesteps 300000
```

### Full Training
For extensive training with more timesteps:
```bash
python main_navigation.py train --num_timesteps 5000000
```

### Using a Different Locomotion Model
If you have trained your own locomotion model or want to use a different checkpoint:
```bash
python main_navigation.py train \
    --locomotion_checkpoint path/to/your/checkpoint \
    --num_timesteps 300000
```

## 2. Navigation Evaluation

### Basic Evaluation (No Video)
Evaluate the trained navigation model without video:
```bash
python main_navigation.py evaluate
```

### Evaluation with Video
Generate video during evaluation:
```bash
python main_navigation.py evaluate --video
```

### Custom Evaluation
Specify checkpoint and number of episodes:
```bash
python main_navigation.py evaluate \
    --checkpoint checkpoints/navigation_binary_*/best \
    --num_episodes 20
```

## 3. Video Generation

### Setup for Video Generation
Before generating videos, set up the environment:
```bash
./setup_environment.sh video
```

### Basic Navigation Video
Generate a simple navigation video:
```bash
python main_navigation.py video --type basic
```

### Video with Information Overlay
Generate a video with goal position and distance information:
```bash
python main_navigation.py video --type info
```

### Video with Walls
Generate navigation video showing wall environment:
```bash
python main_navigation.py video --type walls
```
*Note: Wall navigation training not yet implemented*

### Custom Video Output
Specify checkpoint and output path:
```bash
python main_navigation.py video \
    --type info \
    --checkpoint checkpoints/navigation_binary_*/best \
    --output my_navigation_video.mp4
```

## 4. File Structure

### Navigation System Organization
```
src/navigation_training/
├── training/
│   └── train_hierarchical_binary_success.py
├── evaluation/
│   ├── evaluate_navigation_final.py
│   └── evaluate_navigation_hierarchical.py
├── video_generation/
│   ├── generate_navigation_video_osmesa.py
│   ├── generate_navigation_video_with_info.py
│   └── generate_navigation_video_with_walls.py
└── utils/

main_navigation.py  # Unified CLI interface
```

## 5. Output Locations

- **Checkpoints**: `checkpoints/navigation_binary_YYYYMMDD_HHMMSS/`
- **Training plots**: `plots/navigation_binary_YYYYMMDD_HHMMSS/`
- **Videos**: `videos/navigation_*.mp4`
- **Evaluation results**: `videos/navigation_evaluation_*.json`
- **Training logs**: `logs/` directory

## 6. Common Parameters

### Training Parameters
- `--num_timesteps`: Number of training steps (default: 300,000)
- `--num_envs`: Number of parallel environments (default: 512)
- `--learning_rate`: Learning rate (default: 5e-4)
- `--seed`: Random seed (default: 42)
- `--locomotion_checkpoint`: Path to pre-trained locomotion model

### Environment Configuration
- Room size: 10m x 10m
- Goal radius: 0.5m
- Goal distance range: 2-8m (configurable)
- Episode length: 500 steps
- Wall boundaries: ±5m (for future wall implementation)

## 7. Troubleshooting

### Python Environment Issues
Use system Python 3.10 with proper PYTHONPATH:
```bash
export PYTHONPATH="/workspace/playground_test:/workspace/playground_test/venv/lib/python3.10/site-packages"
/usr/bin/python3.10 main_navigation.py train
```

### Video Generation Issues
1. Ensure you've run `./setup_environment.sh video`
2. Check that `MUJOCO_GL=osmesa` is set
3. Verify libraries: `ldconfig -p | grep osmesa`

### Training Issues
1. Check GPU memory (8GB+ recommended)
2. Verify locomotion checkpoint exists
3. Ensure JAX has GPU support

## 8. Example Workflows

### Complete Navigation Training Workflow
```bash
# 1. Activate environment
./setup_environment.sh activate

# 2. Train navigation model
python main_navigation.py train --num_timesteps 300000

# 3. Evaluate the model
python main_navigation.py evaluate

# 4. Generate video
./setup_environment.sh video
python main_navigation.py video --type info
```

### Using Custom Locomotion Model
```bash
# 1. Train your own locomotion model
python main.py train Go1JoystickFlatTerrain --timesteps 100000000

# 2. Use it for navigation training
python main_navigation.py train \
    --locomotion_checkpoint checkpoints/Go1JoystickFlatTerrain_*/best \
    --num_timesteps 300000
```

## 9. Advanced Features

### Base Locomotion Training
For training new locomotion policies, use the main CLI:
```bash
python main.py train Go1JoystickFlatTerrain --timesteps 100000000
```

### Different Robot Models
The system supports various robots through the main CLI:
```bash
# Berkeley Humanoid
python main.py train BerkeleyHumanoidJoystick --timesteps 10000000

# Spot robot
python main.py train SpotJoystickFlatTerrain --timesteps 10000000
```

## Notes

- The system achieves **100% success rate** in goal reaching after proper training
- Navigation layer is trained on top of frozen locomotion policy
- Training typically converges within 3-4 minutes on RTX 4090
- Physical walls implementation exists in environment but training script not yet created