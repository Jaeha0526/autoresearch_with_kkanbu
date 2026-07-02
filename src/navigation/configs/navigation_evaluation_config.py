"""Contains configs for evaluating a navigation policy."""
from ml_collections import config_dict

# Environment name for navigation evaluation
ENV_NAME = "Go1NavigationForestEnvV5"  # The registered navigation environment name

# Default evaluation configuration
EVAL_CONFIG = config_dict.create(
    # Checkpoints
    navigation_checkpoint="data/navigation/curriculum/Stage3_LongDistance_20250924_200448/checkpoints/best",
    locomotion_checkpoint="example_data/locomotion/training/Go1JoystickFlatTerrain_20250915_031720/checkpoints/000100270080",

    # Evaluation settings
    num_envs=64,
    num_episodes_per_env=10,
    max_steps_per_episode=700,
    seed=42,

    # Output settings
    results_dir="data/navigation/evaluation/results",
    save_plots=True,
    show_plots=False,  # Don't display interactively in CLI
    plot_dir="data/navigation/evaluation/plots",

    # Metrics settings
    compute_all_metrics=True,
    distance_bins=[2.0, 4.0, 6.0, 8.0],

    # Display settings
    verbose=True,
)

