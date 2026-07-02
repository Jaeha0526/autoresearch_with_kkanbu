"""Custom environments for naivgation training."""
# from mujoco_playground import registry
import functools
from typing import Any, Callable, Dict, Optional, Tuple, Type, Union

import jax
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env

from . import (
  go1_navigation_env_v3,
  go1_navigation_forest_env_v3,
  go1_navigation_env_v5,
  go1_navigation_forest_env_v5,
)

_envs = {
    # V3 environments (66D forest, load-bearing as V5's parent class + A/B baseline)
    "Go1NavigationEnvV3": go1_navigation_env_v3.Go1NavigationEnvV3,
    "Go1NavigationForestEnvV3": go1_navigation_forest_env_v3.Go1NavigationForestEnvV3,
    # V5 environments (V3 + velocity smoothness reward + 9D action history obs)
    "Go1NavigationEnvV5": go1_navigation_env_v5.Go1NavigationEnvV5,
    "Go1NavigationForestEnvV5": go1_navigation_forest_env_v5.Go1NavigationForestEnvV5,
}

_cfgs = {
    "Go1NavigationEnvV3": go1_navigation_env_v3.default_config,
    "Go1NavigationForestEnvV3": go1_navigation_forest_env_v3.default_config,
    "Go1NavigationEnvV5": go1_navigation_env_v5.default_config,
    "Go1NavigationForestEnvV5": go1_navigation_forest_env_v5.default_config,
}

def __getattr__(name):
  if name == "ALL_ENVS":
    return tuple(_envs.keys())
  raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

# def register_environment(
#     env_name: str,
#     env_class: Type[mjx_env.MjxEnv],
#     cfg_class: Callable[[], config_dict.ConfigDict],
# ) -> None:
#   """Register a new environment.

#   Args:
#       env_name: The name of the environment.
#       env_class: The environment class.
#       cfg_class: The default configuration.
#   """
#   _envs[env_name] = env_class
#   _cfgs[env_name] = cfg_class


def get_default_config(env_name: str) -> config_dict.ConfigDict:
  """Get the default configuration for an environment."""
  if env_name not in _cfgs:
    raise ValueError(
        f"Env '{env_name}' not found in default configs. Available configs:"
        f" {list(_cfgs.keys())}"
    )
  return _cfgs[env_name]()


def load(
    env_name: str,
    config: Optional[config_dict.ConfigDict] = None,
    config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
) -> mjx_env.MjxEnv:
  """Get an environment instance with the given configuration.

  Args:
      env_name: The name of the environment.
      config: The configuration to use. If not provided, the default
        configuration is used.
      config_overrides: A dictionary of overrides for the configuration.

  Returns:
      An instance of the environment.
  """
  if env_name not in _envs:
    raise ValueError(
        f"Env '{env_name}' not found. Available envs: {_cfgs.keys()}"
    )
  config = config or get_default_config(env_name)
  return _envs[env_name](config=config, config_overrides=config_overrides)


def get_domain_randomizer(
    env_name: str,
) -> Optional[Callable[[mjx.Model, jax.Array], Tuple[mjx.Model, mjx.Model]]]:
    """Get the default domain randomizer for an environment."""
    raise NotImplementedError() # FIXME
    if env_name not in _randomizer:
        print(
            f"Env '{env_name}' does not have a domain randomizer in the locomotion"
            " registry."
        )
        return None
    return _randomizer[env_name]

# # Register environments
# register_environment(
#     "Go1NavigationEnv", 
#     go1_navigation.Go1NavigationEnv, 
#     go1_navigation.default_config
# )

#####################################
# Navigation environments
# from .go1_navigation import Go1NavigationEnv
# from .hierarchical_wrapper import HierarchicalPolicyWrapper

# # Custom environments
# from .go1_custom_identical import Go1CustomIdentical, custom_identical_config

# # Hierarchical navigation wrapper
# from .hierarchical_navigation_wrapper import HierarchicalNavigationWrapper

# __all__ = [
#     # Navigation
#     "Go1NavigationEnv",
#     "HierarchicalPolicyWrapper",
#     # Custom
#     "Go1CustomIdentical",
#     "custom_identical_config",
#     # Hierarchical
#     "HierarchicalNavigationWrapper",
# ]