#!/usr/bin/env python3
"""Input-Jacobian region-sensitivity probe for a PLAIN-MLP control student
(`architecture_type=="mlp"`, `StudentPolicyNetwork` core [512,256,128]; the
pil_control / pil_trajectory / privileged-distillation batch-1+ students per the
§5 core-MLP constraint). Companion to `jacobian_sensitivity_by_region.py`, which
only handles `lidar_attention` and raises on a plain MLP.

CPU-restores a GPU-saved Orbax checkpoint (SingleDeviceSharding partial-restore),
runs sampled demo states through the rebuilt MLP, and reports
||d(action)/d(obs)||_F decomposed into goal vs LIDAR (vs prev-action) regions with
each region's SHARE, the BC-MSE on the demos, and (optional) the LIDAR Frobenius by
nearest-obstacle PROXIMITY quintile (min LIDAR beam) so you can read whether LIDAR
sensitivity is proximity-scaled. Answers: is this MLP student GOAL-dominated or
LIDAR-reactive, and did a training-side change (e.g. LIDAR augmentation) damp /
re-shape the LIDAR->action map?

Promoted from pil_control-B1 mechanism analysis (Turn 3): there the augmentation
DAMPENED LIDAR-frob ~37% (share 0.187->0.137) while PRESERVING proximity scaling
(near/far ~3.4x), and recovered LIDAR authority rank-matched composite across seeds.

Usage:
  PYTHONPATH=<repo>/src JAX_PLATFORMS=cpu \
  python autoresearch_round5b/tools/mlp_student_jacobian_region_probe.py \
    --checkpoint <.../checkpoints/best> --demo <demos.hdf5> --output out.json \
    [--hidden 512,256,128] [--obs-dim 66] [--num-lidar 64] [--goal-dim 2] \
    [--num-samples 1500] [--proximity-bins 5] [--seed 0]

Notes: obs layout assumed [goal(goal-dim), lidar(num-lidar), prev-action(rest)].
For k=0 (66D) prev-action region is empty. CPU-only.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp
from navigation.networks.student_policy_network import StudentPolicyNetwork


def restore(ckpt, hidden, obs_dim, action_size):
    net = StudentPolicyNetwork(hidden_layer_sizes=tuple(hidden), action_size=action_size)
    flax_tree = net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))
    item = {"params": flax_tree}
    sh = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(lambda x: ocp.ArrayRestoreArgs(sharding=sh, dtype=x.dtype), item)
    params = ocp.PyTreeCheckpointer().restore(
        ckpt, args=ocp.args.PyTreeRestore(item=item, restore_args=ra,
                                          partial_restore=True))["params"]
    return net, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help=".../checkpoints/best")
    ap.add_argument("--demo", required=True, help="demo HDF5 (observations, actions)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--hidden", default="512,256,128")
    ap.add_argument("--obs-dim", type=int, default=66)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--action-size", type=int, default=3)
    ap.add_argument("--num-samples", type=int, default=1500)
    ap.add_argument("--proximity-bins", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    hidden = [int(x) for x in a.hidden.split(",")]
    OBS, NL, GD = a.obs_dim, a.num_lidar, a.goal_dim

    import h5py
    with h5py.File(a.demo, "r") as f:
        tot = f["observations"].shape[0]
        rng = np.random.default_rng(a.seed)
        idx = np.sort(rng.choice(tot, size=min(a.num_samples, tot), replace=False))
        obs = jnp.asarray(f["observations"][idx][:, :OBS].astype(np.float32))
        act = np.asarray(f["actions"][idx].astype(np.float32))

    net, params = restore(a.checkpoint, hidden, OBS, a.action_size)
    fwd = lambda o: net.apply(params, o)
    pred = np.asarray(jax.vmap(fwd)(obs))
    bc_mse = float(np.mean((pred - act) ** 2))
    jac = np.asarray(jax.vmap(jax.jacrev(fwd))(obs))  # (N, A, OBS)

    reg = {"goal": (0, GD), "lidar": (GD, GD + NL), "prevact": (GD + NL, OBS)}
    fro = {}
    persample = {}
    for r, (lo, hi) in reg.items():
        if hi <= lo:
            continue
        ps = np.sqrt((jac[:, :, lo:hi] ** 2).sum(axis=(1, 2)))
        persample[r] = ps
        fro[r] = float(ps.mean())
    full_fro = float(np.sqrt((jac ** 2).sum(axis=(1, 2))).mean())
    denom = sum(fro.values())
    share = {r: round(v / denom, 4) for r, v in fro.items()}

    out = {"checkpoint": a.checkpoint, "n_samples": int(obs.shape[0]), "bc_mse": round(bc_mse, 6),
           "full_jac_fro": round(full_fro, 5),
           "region_fro": {r: round(v, 5) for r, v in fro.items()},
           "region_share": share}

    if a.proximity_bins > 0 and "lidar" in persample:
        lidar = np.asarray(obs)[:, GD:GD + NL]
        min_beam = lidar.min(axis=1)
        qs = np.quantile(min_beam, np.linspace(0, 1, a.proximity_bins + 1))
        prox = []
        for i in range(a.proximity_bins):
            hi_inc = (i == a.proximity_bins - 1)
            m = (min_beam >= qs[i]) & (min_beam <= qs[i + 1] if hi_inc else min_beam < qs[i + 1])
            prox.append(round(float(persample["lidar"][m].mean()), 5) if m.sum() else None)
        out["lidar_fro_by_proximity_quintile_near_to_far"] = prox
        if prox[0] and prox[-1]:
            out["lidar_proximity_near_far_ratio"] = round(prox[0] / prox[-1], 3)

    json.dump(out, open(a.output, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", a.output)


if __name__ == "__main__":
    main()
