"""Regression test for the V5 action-history source fix.

`HierarchicalNavigationWrapper.step` must store the RAW (pre-scaling) action
in `state.info["hierarchical_velocity_commands"]`, not the post-scaling
velocity. The downstream V5 action-history feature concatenates this value
into the policy observation, so it must live in the same scale as BC targets
([-1, 1] tanh output) — not in m/s.

The fix is in `src/navigation/envs/hierarchical_navigation_wrapper.py`
(commit 6f11e493d): a `raw_action = action` capture before the
`jp.multiply(action, self._max_velocity)` scaling, and storing `raw_action`
into `updated_info["hierarchical_velocity_commands"]`.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jp
import pytest
from brax.envs.base import State

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from navigation.envs.hierarchical_navigation_wrapper import (  # noqa: E402
    ACTION_SIZE,
    HierarchicalNavigationWrapper,
)


LOCOMOTION_OBS_SIZE = 48
NUM_JOINTS = 12
MAX_VELOCITY = 0.75


class _FakeBaseEnv:
    """Minimal env satisfying HierarchicalNavigationWrapper's interface.

    The wrapper reads `.obs_size`, `.num_joints`, `.max_velocity` at init
    and expects `state.info["locomotion_obs"]["state"]` of shape (48,)
    during step. The env's step preserves info (matching real env
    behavior), so anything the wrapper writes into info before calling
    `self._env.step(...)` survives into the returned state.
    """

    obs_size = 75
    num_joints = NUM_JOINTS
    max_velocity = MAX_VELOCITY
    backend = "mjx"

    def reset(self, rng, min_goal_distance=None, max_goal_distance=None):
        pipeline_state = None
        obs = jp.zeros(self.obs_size)
        info = {"locomotion_obs": {"state": jp.zeros(LOCOMOTION_OBS_SIZE)}}
        return State(pipeline_state=pipeline_state, obs=obs, reward=jp.array(0.0), done=jp.array(0.0), info=info)

    def step(self, state, action):
        return state


def _noop_locomotion_apply_fn(_params, locomotion_obs):
    return jp.zeros(NUM_JOINTS)


@pytest.fixture
def wrapper_scaling_on():
    return HierarchicalNavigationWrapper(
        env=_FakeBaseEnv(),
        locomotion_apply_fn=_noop_locomotion_apply_fn,
        locomotion_params=None,
        locomotion_obs_size=LOCOMOTION_OBS_SIZE,
        raw_action_mode=False,
    )


@pytest.fixture
def wrapper_raw_mode():
    return HierarchicalNavigationWrapper(
        env=_FakeBaseEnv(),
        locomotion_apply_fn=_noop_locomotion_apply_fn,
        locomotion_params=None,
        locomotion_obs_size=LOCOMOTION_OBS_SIZE,
        raw_action_mode=True,
    )


def _initial_state(wrapper):
    state = _FakeBaseEnv().reset(rng=jax.random.PRNGKey(0))
    info = dict(state.info)
    info["hierarchical_velocity_commands"] = jp.zeros(ACTION_SIZE)
    return state.replace(info=info)


def test_reset_initializes_zero_velocity_commands(wrapper_scaling_on):
    state = wrapper_scaling_on.reset(jax.random.PRNGKey(0))
    assert "hierarchical_velocity_commands" in state.info
    assert jp.allclose(state.info["hierarchical_velocity_commands"], jp.zeros(ACTION_SIZE))


@pytest.mark.parametrize("raw_action", [
    jp.array([0.5, -0.3, 0.2]),
    jp.array([-1.0, 1.0, 0.0]),
    jp.array([0.0, 0.0, 0.0]),
])
def test_step_stores_raw_action_when_scaling_on(wrapper_scaling_on, raw_action):
    """With raw_action_mode=False the wrapper scales internally, but the stored
    value must remain the raw pre-scaling action."""
    state = _initial_state(wrapper_scaling_on)
    new_state = wrapper_scaling_on.step(state, raw_action)
    stored = new_state.info["hierarchical_velocity_commands"]
    assert jp.allclose(stored, raw_action), (
        f"expected raw action {raw_action}, got {stored} "
        f"(would be {raw_action * MAX_VELOCITY} if scaled)"
    )


@pytest.mark.parametrize("raw_action", [
    jp.array([0.5, -0.3, 0.2]),
    jp.array([-1.0, 1.0, 0.0]),
])
def test_step_stores_raw_action_when_raw_mode(wrapper_raw_mode, raw_action):
    """With raw_action_mode=True there is no scaling, but the stored value
    must still be the action passed in (sanity check on the same code path)."""
    state = _initial_state(wrapper_raw_mode)
    new_state = wrapper_raw_mode.step(state, raw_action)
    stored = new_state.info["hierarchical_velocity_commands"]
    assert jp.allclose(stored, raw_action)


def test_stored_value_is_not_scaled_by_max_velocity(wrapper_scaling_on):
    """Explicit guard against the pre-fix bug: stored value must NOT equal
    raw_action * max_velocity."""
    raw_action = jp.array([0.5, -0.5, 0.25])
    state = _initial_state(wrapper_scaling_on)
    new_state = wrapper_scaling_on.step(state, raw_action)
    stored = new_state.info["hierarchical_velocity_commands"]
    scaled = raw_action * MAX_VELOCITY
    assert not jp.allclose(stored, scaled), (
        "stored value matches the scaled action — the pre-6f11e493d bug is back"
    )
