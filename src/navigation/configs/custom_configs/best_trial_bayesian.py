from ml_collections import config_dict

LOG_CONFIG = config_dict.create(
    training_path="data/navigation/training",
)

LOCOMOTION_CHECKPOINT = "example_data/locomotion/training/Go1JoystickFlatTerrain_20250915_031720/checkpoints/000100270080"

# Best hyperparameters from trial trial_012
# Risk-adjusted score: 3.486
# Reward mean: 4.415 ± 1.857
RL_CONFIG = config_dict.create(
    # General RL parameters
    num_timesteps=15000000,
    num_evals=25,   # originally 10
    episode_length=None,
    normalize_observations=True,
    reward_scaling=1.0,
    seed=42,

    # PPO specific parameters
    num_envs=512,
    batch_size=10240,
    num_minibatches=4,
    num_updates_per_batch=10,
    unroll_length=20,

    learning_rate=0.0009974376151391092,
    entropy_cost=7.418319308810068e-05,
    discounting=0.9972330486920921,
    gae_lambda=0.9811546986474319,
    clipping_epsilon=0.2,
    action_repeat=1,
    max_grad_norm=0.5,

    network_factory = config_dict.create(
        policy_hidden_layer_sizes=(32, 32),
        value_hidden_layer_sizes=(128, 128),
    ),
)
