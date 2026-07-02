"""
Demo Configuration for Forest Navigation Visualization

This configuration defines scenarios for visualizing the trained PIL forest
student navigating through obstacles. Useful for:
- Debugging specific challenging scenarios
- Creating demo visualizations for presentations
- Testing model behavior with controlled obstacle layouts
"""

from ml_collections import config_dict

# ============================================================================
# Model Checkpoints
# ============================================================================

# Trained student policy (PIL forest navigation)
STUDENT_CHECKPOINT = "data/navigation/imitation/training/forest/bc_training_20251017_144355/checkpoints/best"

# Frozen locomotion policy
LOCOMOTION_CHECKPOINT = "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080"

# ============================================================================
# Output Configuration
# ============================================================================

OUTPUT_DIR = "data/navigation/imitation/demos/forest"

# ============================================================================
# Scenario Configuration
# ============================================================================

SCENARIO_CONFIG = config_dict.create(
    # Scenario name (used for output filenames)
    name="demo_scenario_1",

    # Environment dimensions (forest room size)
    room_xdim=30,  # 30m width
    room_ydim=60,  # 60m length

    # Robot spawn position
    # Set to None for random spawn
    # Set to [x, y] for fixed position (e.g., [5.0, -20.0])
    spawn_position=[5.0, -20.0],

    # Goal position
    # Set to None for random goal
    # Set to [x, y] for fixed position (e.g., [-8.0, 25.0])
    goal_position=[-8.0, 25.0],

    # Obstacle configuration mode
    # "random" - Generate obstacles with density and seed
    # "fixed"  - Use explicit obstacle positions
    obstacle_mode="random",

    # For random mode: obstacle generation parameters
    obstacle_seed=42,         # Random seed for reproducibility
    obstacle_density=0.04,    # Trees per m² (0.04 = 1 tree per 25 m²)
    obstacle_radius=0.3,      # Tree radius in meters

    # For fixed mode: explicit obstacle positions
    # Uncomment and modify this if using obstacle_mode="fixed"
    # fixed_obstacles=[
    #     [2.0, 0.0],
    #     [-3.0, 5.0],
    #     [0.0, 10.0],
    #     [5.0, 15.0],
    #     # Add more [x, y] positions as needed
    # ],

    # Episode parameters
    max_steps=10000,  # Maximum steps before timeout

    # Visualization options
    save_trajectory_plot=True,  # Save trajectory visualization
    save_episode_data=True,     # Save episode metrics to JSON
)

# ============================================================================
# Alternative Scenario Examples
# ============================================================================

# Easy scenario: Short distance, sparse obstacles
EASY_SCENARIO = config_dict.create(
    name="easy_short_distance",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[0.0, -10.0],
    goal_position=[0.0, 10.0],
    obstacle_mode="random",
    obstacle_seed=123,
    obstacle_density=0.02,  # Sparse (1 tree per 50 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# Medium scenario: Moderate distance and obstacles
MEDIUM_SCENARIO = config_dict.create(
    name="medium_diagonal",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=456,
    obstacle_density=0.04,  # Medium (1 tree per 25 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# Hard scenario: Long distance, dense obstacles
HARD_SCENARIO = config_dict.create(
    name="hard_dense_forest",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[0.0, -28.0],
    goal_position=[0.0, 28.0],
    obstacle_mode="random",
    obstacle_seed=789,
    obstacle_density=0.08,  # Dense (1 tree per 12.5 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# Random scenario: Let environment decide everything
RANDOM_SCENARIO = config_dict.create(
    name="random_scenario",
    room_xdim=30,
    room_ydim=60,
    spawn_position=None,  # Random
    goal_position=None,   # Random
    obstacle_mode="random",
    obstacle_seed=None,   # Different obstacles each run
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# Medium scenario variations with different obstacle seeds
MEDIUM_SEED1 = config_dict.create(
    name="medium_seed1",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=101,  # Different seed
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

MEDIUM_SEED2 = config_dict.create(
    name="medium_seed2",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=202,  # Different seed
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

MEDIUM_SEED3 = config_dict.create(
    name="medium_seed3",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=303,  # Different seed
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# ============================================================================
# Generalization Test Scenarios
# ============================================================================
# These scenarios test model robustness across different environmental dimensions
# All use fixed spawn [-10, -20] → goal [10, 20] for consistent comparison

# -----------------------------------------------------------------------------
# Phase 1: Density Variations (Obstacle Density Generalization)
# -----------------------------------------------------------------------------

DENSITY_VERY_SPARSE = config_dict.create(
    name="density_very_sparse",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.01,  # Very sparse (1 tree per 100 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

DENSITY_SPARSE = config_dict.create(
    name="density_sparse",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.02,  # Sparse (1 tree per 50 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

DENSITY_BASELINE = config_dict.create(
    name="density_baseline",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,  # Baseline training density (1 tree per 25 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

DENSITY_DENSE = config_dict.create(
    name="density_dense",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.06,  # Dense (1 tree per 16.7 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

DENSITY_VERY_DENSE = config_dict.create(
    name="density_very_dense",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.10,  # Very dense (1 tree per 10 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

DENSITY_EXTREME = config_dict.create(
    name="density_extreme",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.15,  # Extreme density (1 tree per 6.7 m²)
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# -----------------------------------------------------------------------------
# Phase 2: Size Variations (Obstacle Radius Generalization)
# -----------------------------------------------------------------------------

SIZE_VERY_SMALL = config_dict.create(
    name="size_very_small",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.15,  # Very small obstacles (0.5× baseline)
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_SMALL = config_dict.create(
    name="size_small",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.20,  # Small obstacles (0.67× baseline)
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_BASELINE = config_dict.create(
    name="size_baseline",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.30,  # Baseline training size
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_LARGE = config_dict.create(
    name="size_large",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.40,  # Large obstacles (1.33× baseline)
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_VERY_LARGE = config_dict.create(
    name="size_very_large",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.50,  # Very large obstacles (1.67× baseline)
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_EXTREME = config_dict.create(
    name="size_extreme",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=1.00,  # Extreme obstacles (3.33× baseline, 2m diameter!)
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_EXTREME_SEED1 = config_dict.create(
    name="size_extreme_seed1",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=101,  # Different seed
    obstacle_density=0.04,
    obstacle_radius=1.00,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_EXTREME_SEED2 = config_dict.create(
    name="size_extreme_seed2",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=202,  # Different seed
    obstacle_density=0.04,
    obstacle_radius=1.00,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

SIZE_EXTREME_SEED3 = config_dict.create(
    name="size_extreme_seed3",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=303,  # Different seed
    obstacle_density=0.04,
    obstacle_radius=1.00,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# -----------------------------------------------------------------------------
# Phase 4: Room Size Variations (Spatial Scale Generalization)
# -----------------------------------------------------------------------------

ROOM_SMALL = config_dict.create(
    name="room_small",
    room_xdim=20,  # Small room (44% of baseline area)
    room_ydim=40,
    spawn_position=[-6.7, -13.3],  # Scaled to maintain same relative position
    goal_position=[6.7, 13.3],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

ROOM_BASELINE = config_dict.create(
    name="room_baseline",
    room_xdim=30,  # Baseline training room
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

ROOM_LARGE = config_dict.create(
    name="room_large",
    room_xdim=40,  # Large room (178% of baseline area)
    room_ydim=80,
    spawn_position=[-13.3, -26.7],  # Scaled to maintain same relative position
    goal_position=[13.3, 26.7],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

ROOM_VERY_LARGE = config_dict.create(
    name="room_very_large",
    room_xdim=50,  # Very large room (278% of baseline area)
    room_ydim=100,
    spawn_position=[-16.7, -33.3],  # Scaled to maintain same relative position
    goal_position=[16.7, 33.3],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.04,
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# -----------------------------------------------------------------------------
# Combined Stress Tests (Multiple challenging factors)
# -----------------------------------------------------------------------------

STRESS_DENSE_LARGE = config_dict.create(
    name="stress_dense_large",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.08,   # Dense obstacles
    obstacle_radius=0.5,      # Large radius
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

STRESS_CRAMPED_SPACE = config_dict.create(
    name="stress_cramped_space",
    room_xdim=20,
    room_ydim=40,
    spawn_position=[-6.7, -13.3],
    goal_position=[6.7, 13.3],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.08,   # Dense obstacles in small room
    obstacle_radius=0.3,
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

STRESS_SPARSE_HUGE = config_dict.create(
    name="stress_sparse_huge",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[-10.0, -20.0],
    goal_position=[10.0, 20.0],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.02,   # Sparse but huge obstacles
    obstacle_radius=0.6,      # Very large radius
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

STRESS_WIDE_OPEN_TINY = config_dict.create(
    name="stress_wide_open_tiny",
    room_xdim=50,
    room_ydim=100,
    spawn_position=[-16.7, -33.3],
    goal_position=[16.7, 33.3],
    obstacle_mode="random",
    obstacle_seed=42,
    obstacle_density=0.01,   # Very sparse
    obstacle_radius=0.15,     # Tiny obstacles
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# Fixed obstacles scenario: Custom obstacle layout
CUSTOM_OBSTACLES_SCENARIO = config_dict.create(
    name="custom_obstacle_layout",
    room_xdim=30,
    room_ydim=60,
    spawn_position=[0.0, -20.0],
    goal_position=[0.0, 20.0],
    obstacle_mode="fixed",
    obstacle_radius=0.3,
    # Straight corridor with obstacles on sides
    fixed_obstacles=[
        # Left side obstacles
        [-5.0, -15.0],
        [-5.0, -10.0],
        [-5.0, -5.0],
        [-5.0, 0.0],
        [-5.0, 5.0],
        [-5.0, 10.0],
        [-5.0, 15.0],
        # Right side obstacles
        [5.0, -15.0],
        [5.0, -10.0],
        [5.0, -5.0],
        [5.0, 0.0],
        [5.0, 5.0],
        [5.0, 10.0],
        [5.0, 15.0],
        # Some obstacles in the path
        [0.0, -10.0],
        [2.0, 0.0],
        [-2.0, 10.0],
    ],
    max_steps=10000,
    save_trajectory_plot=True,
    save_episode_data=True,
)

# ============================================================================
# Usage Examples
# ============================================================================

"""
## Run demo with default scenario

```bash
python src/navigation/main.py demo-forest
```

## Run demo with specific scenario

```bash
# Basic scenarios
python src/navigation/main.py demo-forest --scenario easy_short_distance
python src/navigation/main.py demo-forest --scenario medium_diagonal
python src/navigation/main.py demo-forest --scenario hard_dense_forest

# Generalization test scenarios
python src/navigation/main.py demo-forest --scenario density_very_sparse
python src/navigation/main.py demo-forest --scenario size_very_large
python src/navigation/main.py demo-forest --scenario room_large
python src/navigation/main.py demo-forest --scenario stress_dense_large
```

## Generalization Test Scenarios

### Phase 1: Density Variations (94% → 20% success in tests)
- `density_very_sparse` - 0.01 trees/m² (94% success)
- `density_sparse` - 0.02 trees/m² (77% success)
- `density_baseline` - 0.04 trees/m² (77% success - training config)
- `density_dense` - 0.06 trees/m² (61% success)
- `density_very_dense` - 0.10 trees/m² (41% success)
- `density_extreme` - 0.15 trees/m² (20% success)

### Phase 2: Size Variations (78% → 68% success - excellent robustness)
- `size_very_small` - 0.15m radius (68% success)
- `size_small` - 0.20m radius (78% success)
- `size_baseline` - 0.30m radius (77% success - training config)
- `size_large` - 0.40m radius (72% success)
- `size_very_large` - 0.50m radius (69% success)

### Phase 4: Room Size Variations (82% → 47% success - moderate sensitivity)
- `room_small` - 20×40m (82% success)
- `room_baseline` - 30×60m (72% success - training config)
- `room_large` - 40×80m (60% success)
- `room_very_large` - 50×100m (47% success)

### Combined Stress Tests
- `stress_dense_large` - Dense obstacles + large radius
- `stress_cramped_space` - Small room + dense obstacles
- `stress_sparse_huge` - Sparse + huge obstacles (0.6m)
- `stress_wide_open_tiny` - Very large room + tiny obstacles

## Generate video of episode

```bash
python src/navigation/main.py demo-forest --scenario density_extreme --video
```

## Expected Output

After running, you'll find:
- Trajectory plot: `data/navigation/imitation/demos/forest/{scenario_name}/{scenario_name}_trajectory.png`
- Episode data: `data/navigation/imitation/demos/forest/{scenario_name}/{scenario_name}_data.json`
- Video (if --video): `data/navigation/imitation/demos/forest/{scenario_name}/{scenario_name}_video.mp4`

## Scenario Selection

To use a different scenario, modify this config file:
```python
# Change SCENARIO_CONFIG to point to a different scenario
SCENARIO_CONFIG = DENSITY_EXTREME  # or any other scenario
```

Or use the --scenario flag to select by name (recommended).

## Quick Reference

All generalization scenarios use:
- Fixed spawn position: [-10.0, -20.0]
- Fixed goal position: [10.0, 20.0]
- Distance: 44.7m diagonal
- Obstacle seed: 42 (reproducible)

Only the test dimension varies (density, size, room size, or combinations).
"""
