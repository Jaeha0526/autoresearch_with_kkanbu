# @title Import packages for plotting and creating graphics
import json
import itertools
import time
from typing import Callable, List, NamedTuple, Optional, Union
import numpy as np

# @title Import MuJoCo, MJX, and Brax
from datetime import datetime
import functools
import os
from typing import Any, Dict, Sequence, Tuple, Union
from brax import base
from brax import envs
from brax import math
from brax.base import Base, Motion, Transform
from brax.base import State as PipelineState
from brax.envs.base import Env, PipelineEnv, State
from brax.io import html, mjcf, model
from brax.mjx.base import State as MjxState
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from brax.training.agents.sac import networks as sac_networks
from brax.training.agents.sac import train as sac
from etils import epath
from flax import struct
from flax.training import orbax_utils
from IPython.display import HTML, clear_output
import jax
from jax import numpy as jp
from matplotlib import pyplot as plt
import mediapy as media
from ml_collections import config_dict
import mujoco
from mujoco import mjx
import numpy as np
from orbax import checkpoint as ocp

#@title Import The Playground
from mujoco_playground import wrapper
from mujoco_playground import registry
from mujoco_playground.config import locomotion_params

# Get current working directory
current_dir = os.getcwd()
checkpoint_path = f"{current_dir}/example_data/locomotion/training/Go1JoystickFlatTerrain_20250912_204715/checkpoints/000100270080"

config_path = f"{checkpoint_path}/training_progress.json"
with open(config_path, 'r') as f:
    config = json.load(f)
    config = config_dict.ConfigDict(config)
    # print(config)

env_name = config.env_name
env_config = config.env_config
rl_config = config.rl_config

# print(f"{rl_config=}")

# Enable perturbation in the eval env.
env_config.pert_config.enable = True
env_config.pert_config.velocity_kick = [3.0, 6.0]
env_config.pert_config.kick_wait_times = [5.0, 15.0]
env_config.command_config.a = [1.5, 0.8, 2 * jp.pi]

env_config.velocity_kick_range = [0.0, 0.0]  # Disable velocity kick.
env_config.kick_duration_range = [0.05, 0.2]

# Use ppo.train with num_timesteps=0 to load checkpoint
rl_config.num_timesteps = 0
rl_config.num_evals = 1
rl_config.restore_checkpoint_path = checkpoint_path # Edit checkpoint path so that it's not None

# Set up network factory
rl_config_as_dict = rl_config.to_dict()
if "network_factory" in rl_config_as_dict:
    del rl_config_as_dict["network_factory"]
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        **rl_config.network_factory
    )
else:
    network_factory = ppo_networks.make_ppo_networks

# Set up training function
train_kwargs = {
    **rl_config_as_dict,
    'network_factory': network_factory,
}

train_fn = functools.partial(ppo.train, **train_kwargs)
env = registry.load(env_name, config=env_config)
eval_env = registry.load(env_name, config=env_config)

make_inference_fn, params, _ = train_fn(
    environment=env,
    eval_env=eval_env,
    wrap_env_fn=wrapper.wrap_for_brax_training,
    **rl_config_as_dict
)

print(f"Successfully loaded checkpoint from {checkpoint_path}")
    
jit_reset = jax.jit(eval_env.reset)
jit_step = jax.jit(eval_env.step)
jit_inference_fn = jax.jit(make_inference_fn(params, deterministic=True))

#@title Rollout and Render
from mujoco_playground._src.gait import draw_joystick_command

x_vel = 0.0  #@param {type: "number"}
y_vel = 0.0  #@param {type: "number"}
yaw_vel = 3.14  #@param {type: "number"}


def sample_pert(rng):
    rng, key1, key2 = jax.random.split(rng, 3)
    pert_mag = jax.random.uniform(
        key1,
        minval=env_config.velocity_kick_range[0], 
        maxval=env_config.velocity_kick_range[1]
    )
    duration_seconds = jax.random.uniform(
        key2, 
        minval=env_config.kick_duration_range[0], 
        maxval=env_config.kick_duration_range[1]
    )
    duration_steps = jp.round(duration_seconds / eval_env.dt).astype(jp.int32)
    state.info["pert_mag"] = pert_mag
    state.info["pert_duration"] = duration_steps
    state.info["pert_duration_seconds"] = duration_seconds
    return rng

rng = jax.random.PRNGKey(0)
rollout = []
modify_scene_fns = []

swing_peak = []
rewards = []
linvel = []
angvel = []
track = []
foot_vel = []
rews = []
contact = []
command = jp.array([x_vel, y_vel, yaw_vel])

state = jit_reset(rng)
if state.info["steps_since_last_pert"] < state.info["steps_until_next_pert"]:
  rng = sample_pert(rng)
state.info["command"] = command
for i in range(env_config.episode_length):
  if state.info["steps_since_last_pert"] < state.info["steps_until_next_pert"]:
    rng = sample_pert(rng)
  act_rng, rng = jax.random.split(rng)
  ctrl, _ = jit_inference_fn(state.obs, act_rng)
  state = jit_step(state, ctrl)
  state.info["command"] = command
  rews.append(
      {k: v for k, v in state.metrics.items() if k.startswith("reward/")}
  )
  rollout.append(state)
  swing_peak.append(state.info["swing_peak"])
  rewards.append(
      {k[7:]: v for k, v in state.metrics.items() if k.startswith("reward/")}
  )
  linvel.append(env.get_global_linvel(state.data))
  angvel.append(env.get_gyro(state.data))
  track.append(
      env._reward_tracking_lin_vel(
          state.info["command"], env.get_local_linvel(state.data)
      )
  )

  feet_vel = state.data.sensordata[env._foot_linvel_sensor_adr]
  vel_xy = feet_vel[..., :2]
  vel_norm = jp.sqrt(jp.linalg.norm(vel_xy, axis=-1))
  foot_vel.append(vel_norm)

  contact.append(state.info["last_contact"])

  xyz = np.array(state.data.xpos[env._torso_body_id])
  xyz += np.array([0, 0, 0.2])
  x_axis = state.data.xmat[env._torso_body_id, 0]
  yaw = -np.arctan2(x_axis[1], x_axis[0])
  modify_scene_fns.append(
    functools.partial(
        draw_joystick_command,
        cmd=state.info["command"],
        xyz=xyz,
        theta=yaw,
        scl=abs(state.info["command"][0])
        / env_config.command_config.a[0],
    )
  )

print(f"{eval_env=}")
render_every = 2
fps = 1.0 / eval_env.dt / render_every
traj = rollout[::render_every]
mod_fns = modify_scene_fns[::render_every]

scene_option = mujoco.MjvOption()
scene_option.geomgroup[2] = True
scene_option.geomgroup[3] = False
scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
scene_option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True

frames = eval_env.render(
    traj,
    camera="track",
    scene_option=scene_option,
    width=640,
    height=480,
    modify_scene_fns=mod_fns,
)
media.show_video(frames, fps=fps, loop=False)