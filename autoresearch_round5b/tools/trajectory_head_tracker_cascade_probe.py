#!/usr/bin/env python3
"""
pil_trajectory head->tracker cascade decomposition probe.

Isolates WHERE forward-speed / velocity behavior is produced in a pil_trajectory
policy: the waypoint HEAD (TrajectoryPolicyNetwork, obs->20 waypoints) or the
learned holonomic TRACKER (LearnedTrackerNetwork, [wp(20),LIDAR(64),robot_vel(2),
heading(1)]->[vx,vy,vyaw]).

Given a candidate head+tracker and (optionally) a reference head+tracker, over
sampled demo states it reports:
  * the head's emitted near-term waypoint GEOMETRY (forward-x vs lateral-y),
  * a 2x2 head x tracker swap of mean commanded vx (attributes a vx difference to
    the head vs the tracker), and
  * LIDAR-proximity gating: expert vx / cascade vx / head forward-reach by
    nearest-LIDAR quintile (detects inverted/broken brake gating, e.g. slowest in
    open space).

Purpose: for any pil_trajectory batch, answer "is the composite change driven by the
retrained HEAD (waypoint geometry) or the retrained TRACKER (velocity map)?" — the
2x2 swap makes this a one-shot attribution. Built for pil_trajectory-B3 (APF
strafe+brake head re-projected evasion into low-forward/lateral waypoints; the swap
showed vx was tracker-invariant → head-driven collapse).

Restores GPU-saved Orbax checkpoints on CPU via SingleDeviceSharding partial-restore
(JAX_PLATFORMS=cpu). Demo HDF5 must carry observations(>=66D), actions([vx,vy,vyaw]),
robot_headings, robot_positions, episode_starts (the collect_demos_vmap v5 schema).

Usage:
  PYTHONPATH=<repo>/src JAX_PLATFORMS=cpu python trajectory_head_tracker_cascade_probe.py \
     --head <cand_head/checkpoints/best> --tracker <cand_tracker/checkpoints/best> \
     --demo <demos.hdf5> --output out.json \
     [--ref-head <ref_head/best>] [--ref-tracker <ref_tracker/best>] \
     [--num-samples 20000] [--obs-dim 66] [--horizon 10] [--trajectory-scale 5.0] [--seed 3]

--ref-head/--ref-tracker are optional; if given, the 2x2 swap and a reference gating
column are emitted (e.g. compare a retrained head to the frozen B0 head).
"""
import os, argparse, json
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np, h5py
import jax, jax.numpy as jnp
from orbax import checkpoint as ocp
from navigation.networks.student_policy_network import TrajectoryPolicyNetwork
from navigation.networks.learned_tracker_network import (
    LearnedTrackerNetwork, TRACKER_SCALES, TRACKER_OFFSETS)

HEAD_HIDDEN = (512, 256, 128)


def _restore(ckpt, net, in_dim):
    ft = net.init(jax.random.PRNGKey(0), jnp.zeros((1, in_dim)))
    item = {"params": ft}
    sh = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(lambda x: ocp.ArrayRestoreArgs(sharding=sh, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt, args=ocp.args.PyTreeRestore(item=item, restore_args=ra, partial_restore=True))["params"]


def load_head(ckpt, horizon, scale):
    net = TrajectoryPolicyNetwork(hidden_layer_sizes=HEAD_HIDDEN, trajectory_horizon=horizon,
                                  scale_outputs=True, trajectory_scale=scale)
    p = _restore(ckpt, net, 66)
    return jax.jit(lambda o: net.apply(p, o))


def load_trk(ckpt):
    net = LearnedTrackerNetwork(hidden_layer_sizes=(256, 128), scales=TRACKER_SCALES, offsets=TRACKER_OFFSETS)
    p = _restore(ckpt, net, 87)
    return jax.jit(lambda x: net.apply(p, x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--tracker", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ref-head", default=None)
    ap.add_argument("--ref-tracker", default=None)
    ap.add_argument("--num-samples", type=int, default=20000)
    ap.add_argument("--obs-dim", type=int, default=66)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--trajectory-scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    h = load_head(a.head, a.horizon, a.trajectory_scale)
    t = load_trk(a.tracker)
    hr = load_head(a.ref_head, a.horizon, a.trajectory_scale) if a.ref_head else None
    tr = load_trk(a.ref_tracker) if a.ref_tracker else None

    with h5py.File(a.demo, "r") as f:
        N = f["observations"].shape[0]
        cdt = float(f.attrs.get("control_dt", 0.02))
        rng = np.random.RandomState(a.seed)
        sel = np.sort(rng.choice(N - 1, min(a.num_samples, N - 1), replace=False))
        o66 = f["observations"][:, :a.obs_dim][sel].astype(np.float32)
        act = f["actions"][sel].astype(np.float32)
        hd = f["robot_headings"][sel].astype(np.float32)
        pos = f["robot_positions"]
        rvel = ((pos[np.minimum(sel + 1, N - 1)].astype(np.float64) - pos[sel].astype(np.float64)) / cdt).astype(np.float32)
    lidar = o66[:, 2:66]
    nearest = lidar.min(axis=1)

    wp = np.asarray(h(jnp.asarray(o66)))
    wpr = np.asarray(hr(jnp.asarray(o66))) if hr else None

    def feat(w): return np.concatenate([w, lidar, rvel, hd[:, None]], axis=1).astype(np.float32)
    def vx(trk, w): return np.asarray(trk(jnp.asarray(feat(w))))[:, 0]

    out = {"n": int(len(o66)), "expert_vx_mean": float(act[:, 0].mean())}
    out["head_wp2_fwd_x"] = float(wp[:, 2].mean())
    out["head_wp2_lat_y_abs"] = float(np.abs(wp[:, 3]).mean())
    out["head_wp_absmean"] = float(np.abs(wp).mean())
    out["cand_head_cand_trk_vx"] = float(vx(t, wp).mean())
    if wpr is not None:
        out["ref_head_wp2_fwd_x"] = float(wpr[:, 2].mean())
        out["ref_head_wp2_lat_y_abs"] = float(np.abs(wpr[:, 3]).mean())
    if wpr is not None and tr is not None:
        out["swap_2x2"] = {
            "candH_candT": float(vx(t, wp).mean()),
            "refH_candT": float(vx(t, wpr).mean()),
            "candH_refT": float(vx(tr, wp).mean()),
            "refH_refT": float(vx(tr, wpr).mean()),
        }
    # proximity gating quintiles
    q = np.quantile(nearest, [0, .2, .4, .6, .8, 1.0])
    v = vx(t, wp)
    gating = []
    for i in range(5):
        m = (nearest >= q[i]) & (nearest < q[i + 1]) if i < 4 else (nearest >= q[i])
        gating.append({"bin": i, "expert_vx": float(act[m, 0].mean()),
                       "cand_vx": float(v[m].mean()), "head_fwd_x": float(wp[m, 2].mean())})
    out["proximity_gating_open_to_near_is_bin4_to_bin0"] = gating
    far = nearest > q[4]; near = nearest < q[1]
    out["fwd_speed_drop_open_minus_near"] = {
        "expert": float(act[far, 0].mean() - act[near, 0].mean()),
        "candidate": float(v[far].mean() - v[near].mean())}

    with open(a.output, "w") as fo:
        json.dump(out, fo, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
