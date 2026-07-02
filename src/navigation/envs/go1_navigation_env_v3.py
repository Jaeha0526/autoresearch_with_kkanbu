from typing import Any, Dict, Optional, Union
from pathlib import Path

import jax
import jax.numpy as jp
from jax import vmap, debug
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import collision
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

ACTION_SIZE = 3
OBSERVATION_SIZE = 2

# Used by Hierarchical Wrapper.
LOCOMOTION_OBSERVATION_SIZE = 48
NUM_JOINTS = 12

# Joint indices
Q_X_INDEX = 0
Q_Y_INDEX = 1
Q_Z_INDEX = 2
Q_QUAT_INDICES = [3, 4, 5, 6]
Q_FIRST_NONFREE_JOINT_INDEX = 7

EPSILON = 1e-8


def default_config() -> config_dict.ConfigDict:
    """Configuration for scale-invariant navigation environment (V3)."""
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.004,
        episode_length=500,
        Kp=35.0,
        Kd=0.5,
        action_repeat=1,
        action_scale=0.5,
        history_len=1,
        soft_joint_pos_limit_factor=0.95,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(
                joint_pos=0.03,
                joint_vel=1.5,
                gyro=0.2,
                gravity=0.05,
                linvel=0.1,
            ),
        ),
        strategy="pure_rl",
        reward_config=config_dict.create(
            scales=config_dict.create(
                goal_reached=250,
                goal_progress=50,
                goal_distance=-0.01,
                collision=-10,
                fall=-50,
            ),
            tracking_sigma=0.25,
            max_foot_height=0.1,
        ),
        pert_config=config_dict.create(
            enable=False,
            velocity_kick=[0.0, 3.0],
            kick_durations=[0.05, 0.2],
            kick_wait_times=[1.0, 3.0],
        ),
        command_config=config_dict.create(
            max_velocity=[1.5, 0.8, 1.2],
        ),
        room_config=config_dict.create(
            xml_path="src/navigation/xmls/scene_mjx_feetonly_flat_terrain.xml",
            room_xdim=10,
            room_ydim=10,
            wall_buffer=1.0
        ),
        goal_config=config_dict.create(
            goal_radius=0.05,
            max_goal_distance=None,
            min_goal_distance=0.5,
        ),
        spawn_config=config_dict.create(
            method="uniform",
            distance_bias=0.0,
            max_rejection_attempts=100,
        ),
        robot_radius=0.3,
        reference_distance=30 * 2 ** 0.5
    )


class Go1NavigationEnvV3(go1_base.Go1Env):
    """
    Scale-invariant navigation environment with 5D observation.

    Uses two-channel distance encoding that generalizes across room sizes.
    Convention: 1.0 = close, 0.0 = far (matches LIDAR normalization).
    """

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None
    ) -> None:
        xml_path = Path(config.room_config.xml_path).as_posix()
        super().__init__(xml_path=xml_path, config=config, config_overrides=config_overrides)

        print(f"Episode length: {self._config.episode_length} steps")
        self.obs_size = OBSERVATION_SIZE
        self.locomotion_observation_size = LOCOMOTION_OBSERVATION_SIZE
        self.num_joints = NUM_JOINTS
        self.robot_radius = self._config.robot_radius

        # V3: Reference distance for two-channel encoding (reference_distance)
        self.reference_distance = self._config.reference_distance
        print(f"Reference distance (reference_distance): {self.reference_distance}m")

        self.max_velocity = jp.array(self._config.command_config.max_velocity)

        self.room_xdim = self._config.room_config.room_xdim
        self.room_ydim = self._config.room_config.room_ydim
        self._wall_buffer = self._config.room_config.wall_buffer

        print(f"Room size: {(self.room_xdim, self.room_ydim)}")

        self.goal_radius = self._config.goal_config.goal_radius
        print(f"Goal radius: {self.goal_radius}")
        self.max_goal_distance = self._config.goal_config.max_goal_distance
        self.min_goal_distance = self._config.goal_config.min_goal_distance

        self._post_init()

    def _post_init(self) -> None:
        """Initialize joint positions and other constants."""
        self._init_q = jp.array(self._mj_model.keyframe("home").qpos)
        self._default_pose = jp.array(
            self._mj_model.keyframe("home").qpos[Q_FIRST_NONFREE_JOINT_INDEX:]
        )

        self._lowers, self._uppers = self.mj_model.jnt_range[1:].T
        self._soft_lowers = self._lowers * self._config.soft_joint_pos_limit_factor
        self._soft_uppers = self._uppers * self._config.soft_joint_pos_limit_factor

        self._torso_body_id = self._mj_model.body(consts.ROOT_BODY).id
        self._torso_mass = self._mj_model.body_subtreemass[self._torso_body_id]

        self._feet_site_id = np.array(
            [self._mj_model.site(name).id for name in consts.FEET_SITES]
        )
        self._floor_geom_id = self._mj_model.geom("floor").id
        self._feet_geom_id = np.array(
            [self._mj_model.geom(name).id for name in consts.FEET_GEOMS]
        )

        foot_linvel_sensor_adr = []
        for site in consts.FEET_SITES:
            sensor_id = self._mj_model.sensor(f"{site}_global_linvel").id
            sensor_adr = self._mj_model.sensor_adr[sensor_id]
            sensor_dim = self._mj_model.sensor_dim[sensor_id]
            foot_linvel_sensor_adr.append(
                list(range(sensor_adr, sensor_adr + sensor_dim))
            )
        self._foot_linvel_sensor_adr = jp.array(foot_linvel_sensor_adr)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Reset environment with random spawn and goal positions."""
        qpos = self._init_q
        qvel = jp.zeros(self.mjx_model.nv)

        # Randomize robot spawn position
        rng, key = jax.random.split(rng)
        spawn_pos = self._generate_random_position(key, self._wall_buffer)
        xy_indices = jp.array([Q_X_INDEX, Q_Y_INDEX])
        qpos = qpos.at[xy_indices].set(spawn_pos)

        # Randomize yaw orientation
        rng, key = jax.random.split(rng)
        yaw = jax.random.uniform(key, (1,), minval=-jp.pi, maxval=jp.pi)
        quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)
        new_quat = math.quat_mul(qpos[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1], quat)
        qpos = qpos.at[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1].set(new_quat)

        # Initialize robot
        data = mjx_env.init(
            self.mjx_model,
            qpos=qpos,
            qvel=qvel,
            ctrl=qpos[Q_FIRST_NONFREE_JOINT_INDEX:]
        )

        # Generate goal position
        rng, key = jax.random.split(rng)
        goal_pos = self._generate_goal_position(key, spawn_pos, self._wall_buffer)

        info = {
            "rng": rng,
            "goal_position": goal_pos,
            "spawn_position": spawn_pos,
            "obstacle_positions": None,
            "previous_distance_to_goal": jp.linalg.norm(goal_pos - spawn_pos),
            "episode_start_time": 0,
            "locomotion_obs": {}
        }

        metrics = {}
        for k in self._config.reward_config.scales:
            metrics[f"reward/{k}"] = jp.zeros(())

        obs = self._get_obs(data, info)
        action = jp.zeros(self.mjx_model.nu)
        info["locomotion_obs"] = self._get_locomotion_obs(data, info, action)

        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Execute one timestep."""
        def done_step(state, action):
            return state.replace(reward=0.0)

        def active_step(state, action):
            info = state.info
            motor_targets = self._default_pose + action * self._config.action_scale
            data = mjx_env.step(
                self.mjx_model, state.data, motor_targets, self.n_substeps
            )

            obs = self._get_obs(data, info)
            done = self._get_termination(data, info)

            rewards = self._get_reward(data, action, info, state.metrics, done)

            scaled_rewards = {}
            for key, value in rewards.items():
                scale = self._config.reward_config.scales[key]
                scaled_rewards[key] = value * scale

            reward = sum(scaled_rewards.values())

            info["previous_distance_to_goal"] = self._get_goal_distance(data, info)
            info["episode_start_time"] += 1
            info["locomotion_obs"] = self._get_locomotion_obs(data, info, action)

            for key, value in scaled_rewards.items():
                state.metrics[f"reward/{key}"] = value

            done = done.astype(reward.dtype)
            state = state.replace(data=data, obs=obs, reward=reward, done=done)
            return state

        return jax.lax.cond(state.done, done_step, active_step, state, action)

    def _get_termination(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        """Episode terminates on fall, goal reached, or wall collision."""
        fall_termination = self.get_upvector(data)[-1] < 0.0
        wall_termination = self._get_wall_termination(data)
        goal_termination = self._reward_goal_reached(data, info).astype(jp.bool)
        return fall_termination | goal_termination | wall_termination

    def _get_locomotion_obs(self, data: mjx.Data, info: Dict[str, Any], action: jax.Array) -> Dict[str, jax.Array]:
        """Returns observations for the frozen locomotion policy."""
        gyro = self.get_gyro(data)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_gyro = (
            gyro
            + (2 * jax.random.uniform(noise_rng, shape=gyro.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.gyro
        )

        gravity = self.get_gravity(data)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_gravity = (
            gravity
            + (2 * jax.random.uniform(noise_rng, shape=gravity.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.gravity
        )

        joint_angles = data.qpos[7:]
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_joint_angles = (
            joint_angles
            + (2 * jax.random.uniform(noise_rng, shape=joint_angles.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.joint_pos
        )

        joint_vel = data.qvel[6:]
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_joint_vel = (
            joint_vel
            + (2 * jax.random.uniform(noise_rng, shape=joint_vel.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.joint_vel
        )

        linvel = self.get_local_linvel(data)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_linvel = (
            linvel
            + (2 * jax.random.uniform(noise_rng, shape=linvel.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.linvel
        )

        command = jp.zeros(ACTION_SIZE)
        state = jp.hstack([
            noisy_linvel,  # 3
            noisy_gyro,  # 3
            noisy_gravity,  # 3
            noisy_joint_angles - self._default_pose,  # 12
            noisy_joint_vel,  # 12
            action,  # 12
            command,  # 3
        ])  # size 48
        return {"state": state}

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> Dict[str, jax.Array]:
        """
        Returns 2D scale-invariant observation.

        Components:
        - goal_distance (1D): clip(dist/reference_distance, 0, 1) - linear, saturates at reference_distance
        - heading to goal (1D): angle difference (radians) between robot heading and goal direction. 
        Normalized to [-1, 1] where 0 = facing goal, positive = goal to right, negative = goal to left.
        """
        robot_pos = self._get_robot_pos(data)
        goal_pos = info["goal_position"]

        # Goal direction (2D unit vector) - unchanged from V1
        goal_vec = goal_pos - robot_pos
        goal_distance = jp.linalg.norm(goal_vec)
        goal_direction = goal_vec / (goal_distance + EPSILON)

        # Two-channel distance encoding (NEW in V3)
        # Convention: 1.0 = close, 0.0 = far (matches LIDAR)
        goal_distance = jp.clip(goal_distance / self.reference_distance, 0.0, 1.0)

        # Robot heading - unchanged from V1
        quat = data.qpos[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1]
        robot_heading = jp.arctan2(
            2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * (quat[2]**2 + quat[3]**2)
        )

        # Heading to goal
        goal_angle = jp.arctan2(goal_vec[1], goal_vec[0]) # range [-pi, pi]
        heading_to_goal = goal_angle - robot_heading # range [-2pi, 2pi]
        normalized_heading = (heading_to_goal + jp.pi) / (2 * jp.pi) # range [-0.5, 1.5]
        normalized_heading = normalized_heading % 1.0 # range [0, 1]
        normalized_heading = normalized_heading * 2.0 - 1.0  # range [-1, 1]

        # 2D observation (removed normalized_robot_pos from V1)
        state = jp.concatenate([
            jp.array([goal_distance]),     # 1D
            jp.array([normalized_heading]),   # 1D
        ])

        return {"state": state}

    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        metrics: dict[str, Any],
        done: jax.Array,
    ) -> dict[str, jax.Array]:
        """Normalized navigation rewards without scaling."""
        return {
            'goal_reached': self._reward_goal_reached(data, info),
            'goal_distance': self._cost_goal_distance(data, info),
            'goal_progress': self._reward_distance_reduction(data, info),
            'fall': self._cost_fall(data, info),
            'collision': self._cost_collision(data, info)
        }

    @property
    def _room_diagonal(self):
        return jp.sqrt(self.room_xdim ** 2 + self.room_ydim ** 2)

    def _get_robot_pos(self, data: mjx.Data) -> jp.array:
        xy_indices = jp.array([Q_X_INDEX, Q_Y_INDEX])
        robot_pos = data.qpos[xy_indices]
        return robot_pos

    def _get_wall_termination(self, data: mjx.Data) -> jax.Array:
        robot_pos = self._get_robot_pos(data)
        half_x = self.room_xdim / 2
        half_y = self.room_ydim / 2

        in_x_bounds = (robot_pos[0] >= -half_x) & (robot_pos[0] <= half_x)
        in_y_bounds = (robot_pos[1] >= -half_y) & (robot_pos[1] <= half_y)

        inside_room = in_x_bounds & in_y_bounds
        return ~inside_room

    def _cost_collision(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns 1.0 if collision, else 0.0."""
        collision = self._get_wall_termination(data).astype(jp.float32)
        return collision

    ### REWARD HELPER FUNCTIONS ###
    def _get_goal_distance(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns the unnormalized distance between the robot and the goal."""
        robot_pos = self._get_robot_pos(data)
        goal_pos = info['goal_position']
        goal_distance = jp.linalg.norm(goal_pos - robot_pos)
        return goal_distance

    def _reward_goal_reached(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns 1 if goal reached, 0 otherwise."""
        goal_distance = self._get_goal_distance(data, info)
        goal_reached = (goal_distance < self.goal_radius).astype(jp.float32)
        return goal_reached

    def _cost_goal_distance(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns normalized distance penalty (using reference_distance)."""
        goal_distance = self._get_goal_distance(data, info)
        normalized_distance = goal_distance / self.reference_distance
        return normalized_distance

    def _reward_distance_reduction(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns normalized distance reduction reward (using reference_distance)."""
        goal_distance = self._get_goal_distance(data, info)
        prev_distance = info["previous_distance_to_goal"]
        distance_reduction = prev_distance - goal_distance
        normalized_reduction = distance_reduction / self.reference_distance
        return normalized_reduction

    def _cost_fall(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns 1 if robot has fallen, 0 otherwise."""
        has_fallen = (self.get_upvector(data)[-1] < 0.0).astype(jp.float32)
        return has_fallen

    ### RESET HELPER FUNCTIONS ###
    def _generate_random_position(self, rng: jax.Array, buffer: float) -> jax.Array:
        """Generate random position within room bounds."""
        max_coord_x = self.room_xdim / 2 - buffer
        min_coord_x = -max_coord_x

        max_coord_y = self.room_ydim / 2 - buffer
        min_coord_y = -max_coord_y

        rng, x_key, y_key = jax.random.split(rng, 3)
        x = jax.random.uniform(x_key, minval=min_coord_x, maxval=max_coord_x)
        y = jax.random.uniform(y_key, minval=min_coord_y, maxval=max_coord_y)

        return jp.array([x, y])

    def _generate_goal_position(
        self,
        rng: jax.Array,
        spawn_pos: jax.Array,
        buffer: float
    ) -> jax.Array:
        """Generate goal position with curriculum and distance-biased sampling support."""
        has_curriculum = self.max_goal_distance is not None
        method = self._config.spawn_config.method

        if has_curriculum and method == "distance_biased":
            return self._generate_curriculum_distance_biased_goal(rng, spawn_pos, buffer)
        elif has_curriculum:
            return self._generate_curriculum_goal(rng, spawn_pos, buffer)
        elif method == "distance_biased":
            return self._generate_distance_biased_goal(rng, spawn_pos, buffer)
        else:
            return self._generate_random_position(rng, buffer)

    def _generate_distance_biased_goal(
        self,
        rng: jax.Array,
        spawn_pos: jax.Array,
        buffer: float
    ) -> jax.Array:
        """Generate goal using rejection sampling with distance bias."""
        bias = self._config.spawn_config.distance_bias
        max_attempts = self._config.spawn_config.max_rejection_attempts
        max_distance = self._room_diagonal

        def sample_and_check(carry):
            rng, accepted, goal_pos, attempt = carry

            rng, key = jax.random.split(rng)
            candidate_pos = self._generate_random_position(key, buffer)

            distance = jp.linalg.norm(candidate_pos - spawn_pos)
            normalized_distance = distance / max_distance

            acceptance_prob = jp.power(normalized_distance, bias)

            rng, key = jax.random.split(rng)
            uniform_sample = jax.random.uniform(key)

            should_accept = uniform_sample < acceptance_prob

            is_last_attempt = attempt >= max_attempts - 1
            should_update = should_accept | is_last_attempt
            goal_pos = jp.where(should_update, candidate_pos, goal_pos)
            accepted = should_accept | is_last_attempt

            return (rng, accepted, goal_pos, attempt + 1)

        init_goal = jp.zeros(2)
        carry_init = (rng, False, init_goal, 0)

        def continue_condition(carry):
            _, accepted, _, _ = carry
            return ~accepted

        rng, accepted, goal_pos, final_attempt = jax.lax.while_loop(
            continue_condition,
            sample_and_check,
            carry_init
        )

        return goal_pos

    def _generate_curriculum_goal(self, rng: jax.Array, spawn_pos: jax.Array, buffer: float) -> jax.Array:
        """Generate goal position respecting curriculum distance constraints."""
        if self.max_goal_distance is None:
            return self._generate_random_position(rng, buffer)

        def sample_valid_goal(rng):
            goal_pos = self._generate_random_position(rng, buffer)
            distance = jp.linalg.norm(goal_pos - spawn_pos)

            too_close = distance < self.min_goal_distance
            too_far = distance > self.max_goal_distance
            valid = ~too_close & ~too_far

            return goal_pos, valid

        rng_keys = jax.random.split(rng, 10)
        goals, valids = jax.vmap(sample_valid_goal)(rng_keys)

        first_valid_idx = jp.argmax(valids)
        selected_goal = goals[first_valid_idx]

        any_valid = jp.any(valids)
        fallback_goal = self._create_fallback_goal(rng, spawn_pos, buffer)

        return jp.where(any_valid, selected_goal, fallback_goal)

    def _generate_curriculum_distance_biased_goal(
        self,
        rng: jax.Array,
        spawn_pos: jax.Array,
        buffer: float
    ) -> jax.Array:
        """Generate goal using distance bias WITH curriculum constraints."""
        bias = self._config.spawn_config.distance_bias
        max_attempts = self._config.spawn_config.max_rejection_attempts
        max_distance = self.max_goal_distance
        min_distance = self.min_goal_distance

        def sample_and_check(carry):
            rng, accepted, goal_pos, attempt = carry

            rng, key = jax.random.split(rng)
            candidate_pos = self._generate_random_position(key, buffer)

            distance = jp.linalg.norm(candidate_pos - spawn_pos)

            within_curriculum = (distance >= min_distance) & (distance <= max_distance)

            normalized_distance = distance / max_distance
            acceptance_prob = jp.power(normalized_distance, bias)

            rng, key = jax.random.split(rng)
            uniform_sample = jax.random.uniform(key)

            distance_bias_accept = uniform_sample < acceptance_prob
            should_accept = within_curriculum & distance_bias_accept

            is_last_attempt = attempt >= max_attempts - 1
            should_update = should_accept | is_last_attempt
            goal_pos = jp.where(should_update, candidate_pos, goal_pos)
            accepted = should_accept | is_last_attempt

            return (rng, accepted, goal_pos, attempt + 1)

        init_goal = jp.zeros(2)
        carry_init = (rng, False, init_goal, 0)

        def continue_condition(carry):
            _, accepted, _, _ = carry
            return ~accepted

        rng, accepted, goal_pos, final_attempt = jax.lax.while_loop(
            continue_condition,
            sample_and_check,
            carry_init
        )

        any_accepted = accepted
        fallback_goal = self._create_fallback_goal(rng, spawn_pos, buffer)
        return jp.where(any_accepted, goal_pos, fallback_goal)

    def _create_fallback_goal(self, rng: jax.Array, spawn_pos: jax.Array, buffer: float) -> jax.Array:
        """Create fallback goal at max distance when no valid random goals found."""
        rng, angle_key = jax.random.split(rng)
        angle = jax.random.uniform(angle_key, minval=0, maxval=2*jp.pi)

        goal_x = spawn_pos[0] + self.max_goal_distance * jp.cos(angle)
        goal_y = spawn_pos[1] + self.max_goal_distance * jp.sin(angle)

        max_x = self.room_xdim / 2 - buffer
        max_y = self.room_ydim / 2 - buffer

        goal_x = jp.clip(goal_x, -max_x, max_x)
        goal_y = jp.clip(goal_y, -max_y, max_y)

        return jp.array([goal_x, goal_y])
