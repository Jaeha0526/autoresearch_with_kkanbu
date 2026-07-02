"""Input-Jacobian region-sensitivity at the policy's OWN eval-visited states, ANY density.

OOD-state sibling of jacobian_sensitivity_by_region.py. That tool snapshots the Jacobian
at in-distribution expert-DEMO states; this one re-probes the region-sensitivity
decomposition at the policy's own EVAL-VISITED states at arbitrary (incl. OOD) densities,
conditioned on near-collision states — the gap that decides most OOD-competence questions
(a clean in-dist Jacobian rarely carries unchanged to the collision regime).

INPUT: --checkpoint (lidar_attention control student best/ dir), --eval-dir (a single
density's intensity_X dir holding trajectories.npy / obstacle_positions.npy /
goal_positions.npy / commands.npy from main.py-evaluate), --output JSON.
OUTPUT (JSON): all-states + near-collision-states region Jacobian (goal/lidar/prevact)
shares + total ||J||, and front-min-beam percentiles.

Faithful OOD-state reconstruction: the eval rollouts saved per-density
trajectories.npy (100,3001,2 robot xy), obstacle_positions.npy (100,300,2),
goal_positions.npy (100,2), commands.npy (100,3000,3 velocity actions). We rebuild
the exact 75D env observation at sampled visited states using the ENV's own
simulate_lidar_2d_with_obstacles (all circles r=0.3), finite-difference heading,
and recorded action history. Cross-validated against the demo-based delta=0.04
Jacobian to confirm the reconstruction is trustworthy.

Conditions on near-collision states = min of front-sector LIDAR (beams within +-45deg
of heading) below a threshold (obstacle looming ahead).
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp

NUM_LIDAR = 64
MAX_RANGE = 10.0
REF_DIST = 30.0 * 2 ** 0.5   # room diagonal, env reference_distance
CIRCLE_R = 0.3


def build_net(info):
    from navigation.networks.student_policy_network import LIDARAttentionControlNetwork
    goal_dim = int(info["obs_dim"]) - NUM_LIDAR - int(info["action_history_dim"])
    return LIDARAttentionControlNetwork(
        goal_dim=goal_dim, num_lidar_beams=NUM_LIDAR,
        goal_hidden_sizes=tuple(info["goal_hidden_sizes"]),
        lidar_hidden_size=info["lidar_hidden_size"],
        num_attention_heads=info["num_attention_heads"],
        fusion_hidden_sizes=tuple(info["fusion_hidden_sizes"]),
        action_size=int(info.get("action_size", 3)), scale_outputs=True,
        action_history_dim=int(info["action_history_dim"])), goal_dim


def restore_params(ckpt_dir, net, obs_dim):
    flax_tree = net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))
    item = {"params": flax_tree}
    sharding = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(
        lambda x: ocp.ArrayRestoreArgs(sharding=sharding, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt_dir, args=ocp.args.PyTreeRestore(item=item, restore_args=ra,
                                              partial_restore=True))["params"]


def reconstruct_states(eval_dir, n_target, k_hist, rng_seed=0):
    """Rebuild faithful 75D obs at sampled visited states from recorded rollouts."""
    from navigation.utils.lidar_simulation import simulate_lidar_2d_with_obstacles
    traj = np.load(os.path.join(eval_dir, "trajectories.npy"))      # (E,T+1,2)
    obs_pos = np.load(os.path.join(eval_dir, "obstacle_positions.npy"))  # (E,N,2)
    goals = np.load(os.path.join(eval_dir, "goal_positions.npy"))   # (E,2)
    cmds = np.load(os.path.join(eval_dir, "commands.npy"))          # (E,T,3)
    E, T = cmds.shape[0], cmds.shape[1]

    rng = np.random.default_rng(rng_seed)
    # sample (episode, t) pairs with t in [k_hist, T-2] (need next step for heading,
    # and k_hist past commands)
    per_ep = max(1, n_target // E)
    samples = []
    for e in range(E):
        ts = rng.integers(k_hist, T - 2, size=per_ep)
        for t in samples_t(ts):
            samples.append((e, t))
    rng.shuffle(samples)
    samples = samples[:n_target]

    obs_list, near_front = [], []
    # precompute static lidar shape arrays per episode-obstacle count
    for (e, t) in samples:
        pos = traj[e, t]
        nxt = traj[e, t + 1]
        vel = nxt - pos
        heading = float(np.arctan2(vel[1], vel[0])) if np.linalg.norm(vel) > 1e-6 else 0.0
        op = obs_pos[e]                       # (N,2) sentinel padding at -1000
        N = op.shape[0]
        shape_info = np.tile(
            np.array([1, 0, 0, CIRCLE_R, CIRCLE_R, CIRCLE_R, CIRCLE_R, 0.4], np.float32),
            (N, 1))
        orients = np.zeros(N, np.float32)
        stypes = np.zeros(N, np.int32)
        scan = np.asarray(simulate_lidar_2d_with_obstacles(
            robot_pos=jnp.asarray(pos), robot_heading=heading,
            obstacle_positions=jnp.asarray(op), obstacle_shape_info=jnp.asarray(shape_info),
            obstacle_orientations=jnp.asarray(orients), obstacle_shape_types=jnp.asarray(stypes),
            num_beams=NUM_LIDAR, max_range=MAX_RANGE, rng_key=jax.random.PRNGKey(0),
            room_xdim=30.0, room_ydim=30.0, invert_lidar=False))
        gvec = goals[e] - pos
        gdist = float(np.clip(np.linalg.norm(gvec) / REF_DIST, 0.0, 1.0))
        gang = np.arctan2(gvec[1], gvec[0])
        nh = (gang - heading + np.pi) / (2 * np.pi)
        nh = (nh % 1.0) * 2.0 - 1.0
        base = np.array([gdist, nh], np.float32)
        hist = cmds[e, t - k_hist:t].flatten().astype(np.float32)   # (3k,)
        obs = np.concatenate([base, scan, hist]).astype(np.float32)
        obs_list.append(obs)
        # front sector = beams within +-45deg of heading (beam0=forward)
        nb45 = NUM_LIDAR // 8
        front = np.concatenate([scan[:nb45], scan[-nb45:]])
        near_front.append(float(front.min()))
    return np.stack(obs_list), np.array(near_front)


def samples_t(ts):
    return list(ts)


def region_jac(net, params, obs, goal_dim):
    fwd = lambda o: net.apply(params, o)
    obs_j = jnp.asarray(obs)
    outs = np.asarray(jax.vmap(fwd)(obs_j))
    jac = np.asarray(jax.vmap(jax.jacrev(fwd))(obs_j))   # (N,A,obs_dim)
    obs_dim = obs.shape[1]
    REG = {"goal": (0, goal_dim), "lidar": (goal_dim, goal_dim + NUM_LIDAR),
           "prevact": (goal_dim + NUM_LIDAR, obs_dim)}
    full = float(np.sqrt((jac ** 2).sum(axis=(1, 2)).mean()))
    reg_fro = {r: float(np.sqrt((jac[:, :, lo:hi] ** 2).sum(axis=(1, 2)).mean()))
               for r, (lo, hi) in REG.items()}
    tot_sq = sum(v ** 2 for v in reg_fro.values()) or 1.0
    return {
        "n": int(obs.shape[0]),
        "mean_jacobian_fro_full": round(full, 5),
        "region_jacobian_fro": {r: round(v, 5) for r, v in reg_fro.items()},
        "region_sensitivity_share": {r: round(v ** 2 / tot_sq, 5)
                                     for r, v in reg_fro.items()},
        "output_std": np.asarray(outs).std(0).round(5).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval-dir", required=True, help="intensity_X dir with .npy rollout arrays")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-samples", type=int, default=500)
    ap.add_argument("--k-hist", type=int, default=3)
    ap.add_argument("--near-thresh", type=float, default=0.15,
                    help="front-sector min-beam below this = near-collision state")
    a = ap.parse_args()

    info = json.load(open(os.path.join(a.checkpoint, "best_info.json")))
    obs_dim = int(info["obs_dim"])
    net, goal_dim = build_net(info)
    params = restore_params(a.checkpoint, net, obs_dim)

    obs, near_front = reconstruct_states(a.eval_dir, a.num_samples, a.k_hist)
    res = {"checkpoint": a.checkpoint, "eval_dir": a.eval_dir,
           "n_reconstructed": int(obs.shape[0]),
           "front_min_beam_pctiles": {p: round(float(np.percentile(near_front, p)), 4)
                                      for p in (5, 25, 50, 75, 95)}}
    res["all_states"] = region_jac(net, params, obs, goal_dim)
    mask = near_front < a.near_thresh
    res["n_near_collision"] = int(mask.sum())
    if mask.sum() >= 20:
        res["near_collision_states"] = region_jac(net, params, obs[mask], goal_dim)
    else:
        res["near_collision_states"] = f"only {int(mask.sum())} states < {a.near_thresh}"
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
