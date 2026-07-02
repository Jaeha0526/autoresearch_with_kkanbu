"""Matched-state policy-gain gradient vs off-manifold distance — a CONFOUND-CONTROL tool.

Promoted from d09-B4 mechanism analysis (turn 3). The discipline it enforces: when comparing
two (or more) policies' behavior at the states they visit, NEVER compare policy-A-at-its-own-
states vs policy-B-at-its-own-states — that conflates the policy difference with a state-
selection difference (A's bad states are simply more off-manifold than B's good states). This
tool evaluates a chosen input-Jacobian PARTIAL (e.g. goal->yaw restoring gain, or yaw momentum
d(out)/d(own-recent-history)) for SEVERAL checkpoints on ONE SHARED POOL of eval-visited
states, bins the shared states by kNN distance to the demo support (the continuous off-
manifold coordinate), and reports / plots partial(distance) per checkpoint. A real policy-
specific effect shows as one checkpoint's curve separating from the others ACROSS THE SAME
x-axis; a curve that only differs because each policy was read at different states is exposed
as the confound it is.

It reconstructs faithful 75D obs at visited states (LIDAR re-raycast + finite-diff heading +
recorded action history) from the saved rollout arrays, pooling across the supplied eval dirs
so the pool spans near- and far-off-manifold states.

PARTIAL spec: "<out_dim>:<in_idx>" e.g. "2:1" = d(vyaw)/d(heading-to-goal) (goal->yaw gain);
"2:74" = d(vyaw)/d(most-recent vyaw history) (yaw momentum/damping).

INPUT:
  --checkpoints  comma list name=path,name=path,... (each a checkpoints/best or step dir)
  --eval-dirs    comma list of intensity_X dirs to pool visited states from
  --demo         demo HDF5 (observations) defining the on-manifold support
  --output       JSON path     [--plot out.png optional]
OUTPUT (JSON): per-distance-bin mean partial for each checkpoint + overall means.

Usage:
  PYTHONPATH=<repo>/src:<round>/tools python <round>/tools/matched_state_gain_vs_manifold_distance.py \
    --checkpoints ON=<.../on/best>,OFF=<.../off/best> --eval-dirs <ON intensity>,<OFF intensity> \
    --demo <demos.hdf5> --partial 2:1 --output out.json --plot grad.png [--num-samples 700] \
    [--clearance-floor 1.5] [--n-bins 6] [--ref-points 40000]

Applicable when: any "policy A vs policy B at visited states" claim (gain collapse, sensitivity
shift, OOD competence) where the visited-state distributions differ — i.e. almost always.
Also accepts multiple checkpoints of the SAME run (e.g. best vs an intermediate step) to fold
in the early-stop control. lidar_attention students; CPU-only.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys, json, argparse
import numpy as np
import jax, jax.numpy as jnp
import h5py

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import jacobian_sensitivity_by_region as jsr

CIRCLE_R = 0.3


def reconstruct(eval_dir, eps, max_per_ep, k_hist, num_lidar, max_range, ref_dist, rng):
    from navigation.utils.lidar_simulation import simulate_lidar_2d_with_obstacles
    traj = np.load(eval_dir + "/trajectories.npy"); obsp = np.load(eval_dir + "/obstacle_positions.npy")
    goals = np.load(eval_dir + "/goal_positions.npy"); cmds = np.load(eval_dir + "/commands.npy")
    s2g = np.load(eval_dir + "/steps_to_goal.npy"); out = []
    for e in eps:
        T = min(int(s2g[e]) if s2g[e] > 0 else cmds.shape[1], cmds.shape[1])
        ts = np.arange(k_hist, max(k_hist + 1, T - 2))
        if len(ts) > max_per_ep: ts = rng.choice(ts, max_per_ep, replace=False)
        op = obsp[e]; N = op.shape[0]
        si = np.tile(np.array([1, 0, 0, CIRCLE_R, CIRCLE_R, CIRCLE_R, CIRCLE_R, 0.4], np.float32), (N, 1))
        ori = np.zeros(N, np.float32); st = np.zeros(N, np.int32)
        for t in ts:
            pos = traj[e, t]; nxt = traj[e, t + 1]; vel = nxt - pos
            h = float(np.arctan2(vel[1], vel[0])) if np.linalg.norm(vel) > 1e-6 else 0.0
            scan = np.asarray(simulate_lidar_2d_with_obstacles(
                robot_pos=jnp.asarray(pos), robot_heading=h, obstacle_positions=jnp.asarray(op),
                obstacle_shape_info=jnp.asarray(si), obstacle_orientations=jnp.asarray(ori),
                obstacle_shape_types=jnp.asarray(st), num_beams=num_lidar, max_range=max_range,
                rng_key=jax.random.PRNGKey(0), room_xdim=30.0, room_ydim=30.0, invert_lidar=False))
            gvec = goals[e] - pos; gd = float(np.clip(np.linalg.norm(gvec) / ref_dist, 0, 1))
            gang = np.arctan2(gvec[1], gvec[0]); nh = ((gang - h + np.pi) / (2 * np.pi) % 1.0) * 2 - 1
            hist = cmds[e, t - k_hist:t].flatten().astype(np.float32)
            out.append(np.concatenate([[gd, nh], scan, hist]).astype(np.float32))
    return np.stack(out) if out else np.zeros((0, 75), np.float32)


def knn_dist(QS, refS, k=5, chunk=200):
    d = np.zeros(len(QS))
    for s in range(0, len(QS), chunk):
        e = min(s + chunk, len(QS))
        dd = np.linalg.norm(QS[s:e, None, :] - refS[None, :, :], axis=2)
        d[s:e] = np.partition(dd, k, axis=1)[:, :k].mean(1)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", required=True, help="name=path,name=path,...")
    ap.add_argument("--eval-dirs", required=True, help="comma list of intensity dirs to pool")
    ap.add_argument("--demo", required=True)
    ap.add_argument("--partial", default="2:1", help="<out_dim>:<in_idx>, e.g. 2:1=goal->vyaw")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--num-samples", type=int, default=700)
    ap.add_argument("--clearance-floor", type=float, default=1.5)
    ap.add_argument("--n-bins", type=int, default=6)
    ap.add_argument("--ref-points", type=int, default=40000)
    ap.add_argument("--k-hist", type=int, default=3)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--ref-dist", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    cks = dict(kv.split("=", 1) for kv in a.checkpoints.split(","))
    eval_dirs = a.eval_dirs.split(",")
    out_d, in_i = (int(x) for x in a.partial.split(":"))
    rng = np.random.default_rng(a.seed)

    pool = []
    for ed in eval_dirs:
        s2g = np.load(ed + "/steps_to_goal.npy"); Tmax = np.load(ed + "/commands.npy").shape[1]
        eps = np.argsort(-s2g)[:14]  # bias toward long/failing episodes -> spans off-manifold
        pool.append(reconstruct(ed, eps, max(1, a.num_samples // (len(eval_dirs) * 14) + 1),
                                a.k_hist, a.num_lidar, a.max_range, a.ref_dist, rng))
    Q = np.concatenate([p for p in pool if len(p)], 0)

    with h5py.File(a.demo, "r") as f:
        n = f["observations"].shape[0]
        ridx = np.sort(rng.choice(n, min(120000, n), replace=False)); ref = f["observations"][:][ridx]
    clr = ref[:, 2:2 + a.num_lidar].min(1) * a.max_range
    ref = ref[clr > a.clearance_floor][:a.ref_points]
    mu = ref.mean(0); sd = ref.std(0) + 1e-6
    dist = knn_dist((Q - mu) / sd, (ref - mu) / sd)

    gains = {}
    for nm, ck in cks.items():
        info = json.load(open(os.path.join(ck, "best_info.json")))
        net, gd = jsr.build_net(info, a.num_lidar); params = jsr.restore_params(ck, net, int(info["obs_dim"]))
        fwd = lambda o: net.apply(params, o)
        J = np.asarray(jax.vmap(jax.jacrev(fwd))(jnp.asarray(Q)))
        gains[nm] = J[:, out_d, in_i]

    qb = np.quantile(dist, np.linspace(0, 1, a.n_bins + 1))
    bidx = np.clip(np.digitize(dist, qb[1:-1]), 0, a.n_bins - 1)
    binstats = {}
    for b in range(a.n_bins):
        m = bidx == b
        binstats[b] = {"dist_med": float(np.median(dist[m])), "n": int(m.sum()),
                       **{nm: float(gains[nm][m].mean()) for nm in cks}}
    res = {"partial": a.partial, "n_pool": int(len(Q)),
           "overall_mean": {nm: float(gains[nm].mean()) for nm in cks}, "binstats": binstats}
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))

    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6), dpi=100)
        xc = [binstats[b]["dist_med"] for b in range(a.n_bins)]
        for nm in cks:
            plt.plot(xc, [binstats[b][nm] for b in range(a.n_bins)], "o-", label=nm)
        plt.axhline(0, color="k", lw=.5); plt.xlabel("off-manifold kNN distance to demo support")
        plt.ylabel(f"partial d(out{out_d})/d(obs{in_i})"); plt.legend(); plt.grid(alpha=.3)
        plt.title("matched-state gain vs off-manifold distance"); plt.tight_layout()
        plt.savefig(a.plot); print(f"[plot] {a.plot}")


if __name__ == "__main__":
    main()
