"""Shared loaders for the navigation mechanism-analysis tools (R5).

An "arm density-sweep dir" is a directory containing:
    density/intensity_<D>/{commands,trajectories,obstacle_positions,goal_positions,steps_to_goal}.npy
where <D> is the density with a dot->underscore (e.g. 0.16 -> intensity_0_16).

Arrays (per intensity dir):
  commands.npy            (E, T, 3)   emitted body-frame velocity (vx fwd, vy lat, vyaw)
  trajectories.npy        (E, T+1, 2) robot world xy path
  obstacle_positions.npy  (E, K, 2)   obstacle world xy (sentinel -1000 = padding)
  goal_positions.npy      (E, 2)      goal world xy
  steps_to_goal.npy       (E,)        first step reaching goal; == episode_length if never reached

Multiple arm dirs can be passed (e.g. one per swept-hyperparameter value, or per
seed x value) and pooled. Densities default to the R5 six-density sweep.
"""
import os, glob, numpy as np

DEFAULT_DENSITIES = ["0.01", "0.02", "0.04", "0.08", "0.12", "0.16"]
GOAL_R = 0.6
SENTINEL_ABS = 16.0  # |coord| >= this -> padding/out-of-room obstacle


def dens_dirname(d):
    return "intensity_" + str(d).replace(".", "_")


def find_arm_dirs(root, pattern="*"):
    """Return arm dirs under root. An arm dir has a density/ subdir.
    Handles both a single arm dir and a tree of them (e.g. seed_*/beta_*).
    """
    if os.path.isdir(os.path.join(root, "density")):
        return [root]
    hits = []
    for p in glob.glob(os.path.join(root, "**", "density"), recursive=True):
        hits.append(os.path.dirname(p))
    return sorted(set(hits))


def load_intensity(arm_dir, dens):
    p = os.path.join(arm_dir, "density", dens_dirname(dens))
    def L(n):
        f = os.path.join(p, n)
        return np.load(f) if os.path.exists(f) else None
    cmd = L("commands.npy")
    traj = L("trajectories.npy")
    if cmd is None or traj is None:
        return None
    T = cmd.shape[1]
    return dict(
        cmd=cmd,
        traj=traj[:, : T + 1, :],
        goal=L("goal_positions.npy"),
        obs=L("obstacle_positions.npy"),
        s2g=L("steps_to_goal.npy"),
        T=T,
    )


def nearest_obs_dist(traj_xy, obs_xy):
    """traj_xy (T,2), obs_xy (K,2) -> (T,) nearest in-room obstacle distance."""
    if obs_xy is None:
        return np.full(traj_xy.shape[0], 99.0, np.float32)
    m = (np.abs(obs_xy[:, 0]) < SENTINEL_ABS) & (np.abs(obs_xy[:, 1]) < SENTINEL_ABS)
    o = obs_xy[m]
    if len(o) == 0:
        return np.full(traj_xy.shape[0], 99.0, np.float32)
    return np.linalg.norm(traj_xy[:, None, :] - o[None, :, :], axis=2).min(1)


def reached_mask(traj, goal, s2g, T, goal_r=GOAL_R):
    """Per-episode bool: reached goal (== success)."""
    mind = np.linalg.norm(traj - goal[:, None, :], axis=2).min(1)
    return (s2g < T) & (mind < goal_r)
