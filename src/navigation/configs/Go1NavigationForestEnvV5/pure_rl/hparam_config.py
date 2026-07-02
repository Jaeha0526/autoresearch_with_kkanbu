from ml_collections import config_dict

HPARAM_CONFIG = config_dict.create(
    num_trials = 50,
    num_timesteps = 16_000_000,
    learning_rate_bounds = [1e-4, 1.5e-3],
    entropy_bounds = [1e-5, 0.02],
    unroll_lengths = [15, 20, 25],  # Discrete meaningful values
    gamma_bounds = [0.98, 0.999],
    lam_bounds = [0.92, 0.98],
    # Fixed network architecture - no longer tuning network sizes
    # Note: V5 has 75D observations (2D base + 64D LIDAR + 9D action history)
)