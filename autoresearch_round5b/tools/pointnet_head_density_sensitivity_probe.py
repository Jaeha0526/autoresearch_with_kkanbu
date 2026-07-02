"""Architectural density-sensitivity probe for a trained PointNet set-encoder
LIDAR head (architecture_type == 'pointnet_set'; d08-family).

Purpose
-------
Test directly whether a permutation-invariant max(+mean)-pool LIDAR head produces
a policy output that is INVARIANT to obstacle count/proximity — i.e. whether the
§12.8 "density-invariant by construction" property holds, and is therefore the
cause of an OOD-density collision collapse. Three probes:

  P1 max-pool attribution : of the 128 max-pool descriptor channels, which beams
     win, bucketed by range (nearest obstacle vs free/no-return). Shows whether the
     pooled descriptor is dominated by free-space beams.
  P2 input-gradient       : mean |d(forward velocity)/d(beam)| per obstacle-proximity
     rank, on real observations. Shows which beams the policy actually reads and how
     strongly.
  P3 clutter saturation   : (a) single obstacle approaching head-on; (b) nearest
     obstacle fixed, add N surrounding obstacles. Measures vx/|yaw|. A flat response
     = density-invariant output = the bug.

Restore note: navigation BC checkpoints are saved with GPU sharding and carry NO
normalizer (eval uses identity normalization). This tool restores to host numpy via
construct_restore_args + RestoreArgs(restore_type=np.ndarray), so it runs CPU-only on
a login node, and feeds RAW lidar (identity norm), matching eval.

Input
-----
--checkpoint : path to the trained `best` checkpoint dir (pointnet_set).
--hdf5       : training/demo hdf5 with `observations` (N,69) for P1/P2 real-obs probes.
--n-obs      : number of random observations to sample (default 600).
--goal-dim/--n-beams : obs layout [goal | lidar | action_history] (defaults 2/64).
--output     : JSON path for the probe metrics.

Applicable when
---------------
Any pointnet_set / set-pool LIDAR head whose OOD-density behavior you want to explain
at the architecture level. The forward pass is re-implemented from restored weights
(PointNet head: Dense_0 2->64, Dense_1 64->128, descriptor 256->128; core 512/256/128
Swish; tanh*scale, scales (.75,.6,1.2) offsets (.75,0,0)) — if the head/core shapes
differ, adjust accordingly. For other architectures (lidar_attention, circular_cnn)
the attribution/gradient ideas port but the forward must be re-implemented.
"""
import argparse, json, os
import numpy as np
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp


def restore_params(ckpt):
    ck = ocp.PyTreeCheckpointer()
    meta = ck.metadata(ckpt)
    ra = jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray),
                                ocp.checkpoint_utils.construct_restore_args(meta.item_metadata))
    data = ck.restore(ckpt, restore_args=ra)
    p = data["params"]["params"]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-obs", type=int, default=600)
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--n-beams", type=int, default=64)
    args = ap.parse_args()
    G, NB = args.goal_dim, args.n_beams

    p = restore_params(args.checkpoint)
    P = {k: jnp.asarray(v) for k, v in [
        ("hd0w", p["lidar_head"]["Dense_0"]["kernel"]), ("hd0b", p["lidar_head"]["Dense_0"]["bias"]),
        ("hd1w", p["lidar_head"]["Dense_1"]["kernel"]), ("hd1b", p["lidar_head"]["Dense_1"]["bias"]),
        ("dw", p["lidar_head"]["descriptor"]["kernel"]), ("db", p["lidar_head"]["descriptor"]["bias"]),
        ("c0w", p["Dense_0"]["kernel"]), ("c0b", p["Dense_0"]["bias"]),
        ("c1w", p["Dense_1"]["kernel"]), ("c1b", p["Dense_1"]["bias"]),
        ("c2w", p["Dense_2"]["kernel"]), ("c2b", p["Dense_2"]["bias"]),
        ("aow", p["action_out"]["kernel"]), ("aob", p["action_out"]["bias"]),
    ]}
    ang = jnp.linspace(0, 2 * jnp.pi, NB, endpoint=False)
    coords = jnp.stack([jnp.cos(ang), jnp.sin(ang)], -1)
    coords_np = np.array(coords)

    def fwd(obs_row):
        o = jnp.asarray(obs_row)
        goal = o[:G]; lidar = o[G:G + NB]; ah = o[G + NB:]
        pts = lidar[:, None] * coords
        x = jax.nn.relu(pts @ P["hd0w"] + P["hd0b"])
        x = jax.nn.relu(x @ P["hd1w"] + P["hd1b"])
        pooled = jnp.concatenate([jnp.max(x, 0), jnp.mean(x, 0)])
        desc = pooled @ P["dw"] + P["db"]
        h = jnp.concatenate([desc, goal, ah])
        for w, b in [("c0w", "c0b"), ("c1w", "c1b"), ("c2w", "c2b")]:
            h = jax.nn.swish(h @ P[w] + P[b])
        out = jnp.tanh(h @ P["aow"] + P["aob"])
        return out * jnp.array([0.75, 0.6, 1.2]) + jnp.array([0.75, 0.0, 0.0])

    d0w, d0b = np.array(p["lidar_head"]["Dense_0"]["kernel"]), np.array(p["lidar_head"]["Dense_0"]["bias"])
    d1w, d1b = np.array(p["lidar_head"]["Dense_1"]["kernel"]), np.array(p["lidar_head"]["Dense_1"]["bias"])

    def phi(lidar):  # (B,NB) -> (B,NB,128)
        pts = lidar[:, :, None] * coords_np[None]
        x = np.maximum(pts @ d0w + d0b, 0.0)
        return np.maximum(x @ d1w + d1b, 0.0)

    import h5py
    with h5py.File(args.hdf5, "r") as f:
        N = f["observations"].shape[0]
        idx = np.sort(np.random.RandomState(0).choice(N, args.n_obs, replace=False))
        obs = f["observations"][idx].astype(np.float32)
    raw = obs[:, G:G + NB]

    # P1
    x = phi(raw); winner = x.argmax(1)
    rank = np.argsort(np.argsort(raw, 1), 1)
    win_rank = np.take_along_axis(rank, winner, 1)
    win_range = np.take_along_axis(raw, winner, 1)
    P1 = dict(frac_nearest=float(np.mean(win_rank == 0)),
              frac_near8=float(np.mean(win_rank < 8)),
              frac_freebeam=float(np.mean(win_range > 0.98)),
              mean_win_range=float(win_range.mean()))

    # P2
    jac = jax.vmap(jax.grad(lambda o: fwd(o)[0]))(jnp.asarray(obs))
    absj = np.abs(np.array(jac)[:, G:G + NB])
    sens = np.array([absj[rank == r].mean() for r in range(NB)])
    P2 = dict(nearest1=float(sens[0]), nearest4=float(sens[:4].mean()),
              mid=float(sens[16:48].mean()), far16=float(sens[-16:].mean()))

    # P3
    base = np.median(obs, 0).astype(np.float32)

    def scan(front, nex, exr=0.35):
        L = np.ones(NB, np.float32); L[0] = front
        if nex > 0:
            stp = max(1, NB // (nex + 1))
            for i in range(1, nex + 1):
                L[(i * stp) % NB] = min(L[(i * stp) % NB], exr)
        o = base.copy(); o[G:G + NB] = L; return o

    approach = {f"{fr:.2f}": float(np.array(fwd(scan(fr, 0)))[0])
                for fr in [1.0, 0.6, 0.4, 0.25, 0.15, 0.08]}
    clutter = [float(np.array(fwd(scan(0.30, ne)))[0]) for ne in [0, 2, 4, 8, 16, 32]]
    P3 = dict(approach_vx=approach, clutter_vx=clutter,
              clutter_vx_delta=clutter[-1] - clutter[0])

    out = dict(P1_maxpool_attribution=P1, P2_grad_sensitivity=P2, P3_clutter=P3)
    print(json.dumps(out, indent=2))
    json.dump(out, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
