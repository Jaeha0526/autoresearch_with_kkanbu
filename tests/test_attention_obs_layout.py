"""Unit test for the LIDAR-attention observation-layout inference.

The LIDAR-attention feature extractor carves the observation vector by fixed
position: [goal(goal_dim), lidar(num_lidar_beams), action_history(k*3)]. The
helper `infer_attention_obs_layout` must return the correct split so the
attention networks (IQL/CQL actor+critic+value, PIL control/trajectory) read
LIDAR from obs[2:66] and the action history from obs[66:], for ANY k.

Regression target: a V5 k=1 observation is 2 + 64 + 3 = 69D. The old per-trainer
`obs_dim`-based ladder mapped 69D -> goal_dim=5 (legacy "V2"), which mis-sliced
LIDAR as obs[5:69] and dropped the history. The helper must key off obs_format,
not obs_dim, and return goal_dim=2 / action_history_dim=3 for V5 69D.

Run: python tests/test_attention_obs_layout.py   (no pytest dependency)
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from navigation.networks.student_policy_network import infer_attention_obs_layout  # noqa: E402


CASES = [
    # (obs_dim, obs_format) -> (goal_dim, num_lidar_beams, action_history_dim)
    ((75, "v5"), (2, 64, 9)),   # k=3 default
    ((69, "v5"), (2, 64, 3)),   # k=1 sliced  <-- the bug case (was goal_dim=5, hist=0)
    ((72, "v5"), (2, 64, 6)),   # k=2 sliced
    ((66, "v5"), (2, 64, 0)),   # k=0
    ((66, "v3"), (2, 64, 0)),   # V3 baseline, no history
]


def main() -> int:
    failures = []
    for (obs_dim, fmt), expected in CASES:
        got = infer_attention_obs_layout(obs_dim, obs_format=fmt)
        if tuple(got) != expected:
            failures.append(f"  obs_dim={obs_dim} fmt={fmt}: expected {expected}, got {tuple(got)}")
    if failures:
        print("FAIL: infer_attention_obs_layout\n" + "\n".join(failures))
        return 1
    print(f"PASS: infer_attention_obs_layout ({len(CASES)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
