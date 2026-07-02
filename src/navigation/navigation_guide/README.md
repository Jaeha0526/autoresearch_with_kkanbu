# Navigation Guide

This guide provides comprehensive documentation for the hierarchical navigation system that achieves 100% success rate in goal-reaching tasks.

## Overview

The navigation system uses a hierarchical approach:
- **Frozen locomotion policy**: Pre-trained base controller for walking
- **Trainable navigation layer**: High-level policy for goal reaching
- **Unified CLI**: Single interface via `main_navigation.py`

## Quick Start

### 1. Environment Setup

```bash
# Full setup (first time)
./setup_environment.sh

# Quick activation (daily use)
./setup_environment.sh activate

# Video generation setup
./setup_environment.sh video
```

### 2. Training Navigation

```bash
# Standard training (achieves 100% success in 3-4 minutes)
python main_navigation.py train --num_timesteps 300000

# Quick test
python main_navigation.py train --num_timesteps 30000

# Custom locomotion model
python main_navigation.py train --locomotion_checkpoint path/to/model
```

### 3. Evaluation

```bash
# Evaluate without video
python main_navigation.py evaluate

# Evaluate with video
python main_navigation.py evaluate --video
```

### 4. Video Generation

```bash
# Set up video environment
./setup_environment.sh video

# Generate basic video
python main_navigation.py video --type basic

# Generate video with information overlay
python main_navigation.py video --type info

# Generate video with walls (environment visualization)
python main_navigation.py video --type walls
```

## File Organization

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

## Documentation

- **[navigation_summary.md](navigation_summary.md)** - Technical overview of the system
- **[navigation_commands.md](navigation_commands.md)** - Complete command reference

## Key Features

- **100% Success Rate**: Reliable goal reaching after training
- **Fast Training**: 3-4 minutes on RTX 4090
- **Unified Interface**: Single CLI for all navigation tasks
- **Video Generation**: 3D visualization with OSMesa
- **Hierarchical Design**: Separates locomotion from navigation

## System Architecture

```
main_navigation.py (CLI)
       ↓
Navigation Policy (Trainable)
       ↓
Hierarchical Wrapper
       ↓
Locomotion Policy (Frozen)
       ↓
MuJoCo Simulation
```

## Performance

- **Training Time**: 3-4 minutes for 300k steps
- **Success Rate**: 100% goal reaching
- **Goal Distance**: 2-8 meters
- **Room Size**: 10x10 meters
- **Default Locomotion Model**: `examples/checkpoints/Go1JoystickFlatTerrain_20250630_224046/best`

## Troubleshooting

### Python Environment
If you encounter import errors:
```bash
export PYTHONPATH="/workspace/playground_test:/workspace/playground_test/venv/lib/python3.10/site-packages"
/usr/bin/python3.10 main_navigation.py train
```

### Video Generation
- Ensure OSMesa is installed: `ldconfig -p | grep osmesa`
- Run setup: `./setup_environment.sh video`
- Check backend: `echo $MUJOCO_GL` (should be "osmesa")

### Training Issues
- Check GPU memory (8GB+ recommended)
- Verify locomotion checkpoint exists
- Ensure JAX has GPU support

## Common Errors

- **"No locomotion checkpoint"**: Check path exists in examples/checkpoints/
- **"CUDA error"**: Run `./setup_environment.sh cuda`
- **"Video fails"**: Install OSMesa libraries

## Files and Outputs

### Checkpoints
- `checkpoints/navigation_binary_*/` - Trained navigation models

### Videos
- `videos/navigation_*.mp4` - Generated videos with robot, goals, and trajectories

### Logs & Plots
- `logs/` - Training progress and metrics
- `plots/navigation_binary_*/` - Training curves

## Note on Missing Features

The physical walls training script (`train_hierarchical_physical_walls.py`) referenced in some older documentation was never implemented. The wall environment exists at `src/locomotion_training/envs/go1_navigation_with_walls.py` but lacks a dedicated training script. This feature is planned for future updates.

---

For detailed technical information, see [CURRENT_STATUS.md](../CURRENT_STATUS.md) and [project_history.md](../project_history.md).