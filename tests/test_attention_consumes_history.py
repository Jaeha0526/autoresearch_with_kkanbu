"""Behavior guard: the LIDAR-attention network must CONSUME the action history
when the obs layout is inferred for a V5 k>=1 observation.

This is the user-facing effect of `infer_attention_obs_layout`: with the correct
layout (goal_dim=2, action_history_dim=k*3) the attention policy's output depends
on the action-history dims of the observation. With the old layout that dropped
history (action_history_dim=0), changing those dims has no effect — the bug this
change fixes.

Run: python tests/test_attention_consumes_history.py   (no pytest dependency)
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from navigation.networks.student_policy_network import (  # noqa: E402
    LIDARAttentionControlNetwork,
    infer_attention_obs_layout,
)

OBS_DIM = 69  # V5 k=1: 2 goal + 64 lidar + 3 history
HISTORY_SLICE = slice(66, 69)  # the action-history tail


def _outputs_for(goal_dim, action_history_dim):
    net = LIDARAttentionControlNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=64,
        action_history_dim=action_history_dim,
    )
    key = jax.random.PRNGKey(0)
    o1 = jax.random.normal(key, (1, OBS_DIM))
    o2 = o1.at[:, HISTORY_SLICE].add(3.0)  # perturb ONLY the history dims
    params = net.init(key, o1)
    return net.apply(params, o1), net.apply(params, o2)


def main() -> int:
    failures = []

    # Correct layout from the helper -> history must change the output.
    goal_dim, _, hist = infer_attention_obs_layout(OBS_DIM, obs_format="v5")
    if (goal_dim, hist) != (2, 3):
        failures.append(f"  helper layout for 69D v5 = (goal={goal_dim}, hist={hist}), expected (2, 3)")
    y1, y2 = _outputs_for(goal_dim, hist)
    if jnp.allclose(y1, y2):
        failures.append("  attention output did NOT change when history dims changed (history ignored)")

    # Old buggy layout (history dropped) -> output must be identical -> proves the bug.
    z1, z2 = _outputs_for(2, 0)
    if not jnp.allclose(z1, z2):
        failures.append("  control case: action_history_dim=0 unexpectedly consumed history")

    if failures:
        print("FAIL: attention consumes history\n" + "\n".join(failures))
        return 1
    print("PASS: attention consumes history at k=1 (and ignores it at k=0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
