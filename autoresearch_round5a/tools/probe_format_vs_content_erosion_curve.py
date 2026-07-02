"""probe_format_vs_content_erosion_curve.py

Format-vs-content decodability erosion curve for a safety scalar across a run's
intermediate training checkpoints.

WHY THIS EXISTS (the new capability vs `probe_erosion_curve_over_training.py`):
The existing erosion tool plots a LINEAR probe R^2 vs training-step curve only.
A decaying linear R^2 is ambiguous: it can mean the network LOST the information,
OR that the information is fully retained but the axis stopped being AFFINE (the
network warped the scalar into a task-shaped nonlinear geometry as it optimized
for control). Those two have OPPOSITE implications for checkpoint selection.

This tool disambiguates them by decoding the same target from the same frozen-core
embedding with BOTH:
  - a LINEAR ridge probe        -> information FORMAT (is it on a straight axis?)
  - a NONLINEAR RBF-kernel-ridge -> information CONTENT (is it there at all?)
and plotting both R^2 curves vs training step. When linear R^2 decays while
nonlinear R^2 stays flat/high, the information did not leave; it stopped being
affine. That is the mechanism behind the recurring failure mode "a linear-probe-
gated checkpoint selector anti-predicts closed-loop performance" (it picks the
early, under-trained checkpoint of maximal affine redundancy and penalizes the
finished control representation).

Provenance: promoted from d08-B2 mechanism analysis (turn 2). In that run the
linear branch reproduced the canonical clearance-probe selection JSON to 4 decimal
places (same quantity), and demonstrated linear R^2 peaking 0.745@100k -> 0.411@600k
while nonlinear R^2 rose to ~0.79@100k and stayed flat ~0.74-0.79 through 600k.

INPUT
  --checkpoints-dir   Run's checkpoints/ dir (holds numeric step subdirs + best/).
  --dataset           HDF5 demo dataset (provides robot_positions / robot_headings
                      for the held-out probe set; e.g. v5_clean.hdf5).
  --scenarios         Scenario pickle used to look up per-episode obstacle sets
                      (e.g. scenarios_30x30_v5.pkl) for re-raycast + true clearance.
  --src-path          Path to the experiment's src/ (for the network + contrastive
                      re-raycast imports). Prepended to sys.path.
  --output            Output JSON (list of [step, linear_R2, nonlinear_R2]).
OPTIONAL
  --target            Safety scalar to decode. Default: nearest_obstacle_dist.
  --n-probe           Held-out probe-set size (default 4000).
  --steps             Comma-separated step subdir names to probe (default: all
                      numeric step dirs found, sorted, plus best/).
  --obstacle-radius   Obstacle radius for clearance (default 0.3).
  --max-pad           Max obstacles per episode for the index (default 96).
  --num-beams         LIDAR beams (default 64).
  --max-range         LIDAR max range (default 10.0).
  --plot              Optional PNG of the two R^2 curves vs step.

OUTPUT
  JSON list of [step_name, linear_R2, nonlinear_R2]. A WIDENING nonlinear-minus-
  linear gap with a FLAT nonlinear curve is the format-warp signature; a joint
  decay of both is genuine information loss.

APPLICABLE WHEN
  You are using a probe-R^2-vs-training-step curve to SELECT or DIAGNOSE checkpoints
  (or to read an invariance-auxiliary's effect on a safety feature) and need to know
  whether a decaying probe R^2 means the feature was LOST or merely re-encoded into a
  non-affine geometry. Pair with `probe_erosion_curve_over_training.py` (linear-only,
  eval-rollout probe set) and `embedding_geometry_recoverability_ab.py` (A/B linear
  decodability of two matched checkpoints).
"""
import os, sys, glob, json, argparse

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
import numpy as np


def ridge_r2(X, y, alpha=1.0, seed=0):
    """Linear ridge test-R^2 (70/30), standardized features. Information FORMAT."""
    rs = np.random.default_rng(seed)
    idxp = rs.permutation(len(y)); ntr = int(0.7 * len(y))
    tr, te = idxp[:ntr], idxp[ntr:]
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-8
    Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    w = np.linalg.solve(A, Xtr.T @ (y[tr] - y[tr].mean()))
    pred = Xte @ w + y[tr].mean()
    return float(1 - ((y[te] - pred) ** 2).sum() / (((y[te] - y[te].mean()) ** 2).sum() + 1e-12))


def kernel_ridge_r2(X, y, alpha=1.0, seed=0):
    """RBF-kernel-ridge test-R^2 (70/30), median bandwidth. Information CONTENT."""
    rs = np.random.default_rng(seed)
    idxp = rs.permutation(len(y)); ntr = int(0.7 * len(y))
    tr, te = idxp[:ntr], idxp[ntr:]
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-8
    Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
    ss = Xtr[rs.choice(len(Xtr), min(500, len(Xtr)), replace=False)]
    d2 = ((ss[:, None] - ss[None]) ** 2).sum(-1)
    gamma = 1.0 / (np.median(d2[d2 > 0]) + 1e-8)

    def K(A, B):
        aa = (A * A).sum(1)[:, None]; bb = (B * B).sum(1)[None, :]
        return np.exp(-gamma * np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0))

    ym = y[tr].mean()
    w = np.linalg.solve(K(Xtr, Xtr) + alpha * np.eye(len(tr)), y[tr] - ym)
    pred = K(Xte, Xtr) @ w + ym
    return float(1 - ((y[te] - pred) ** 2).sum() / (((y[te] - y[te].mean()) ** 2).sum() + 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints-dir", required=True, help="Run's checkpoints/ dir")
    ap.add_argument("--dataset", required=True, help="HDF5 demo dataset (poses)")
    ap.add_argument("--scenarios", required=True, help="Scenario pickle (per-episode obstacles)")
    ap.add_argument("--src-path", required=True, help="Experiment src/ path for imports")
    ap.add_argument("--output", required=True, help="Output JSON path")
    ap.add_argument("--target", default="nearest_obstacle_dist")
    ap.add_argument("--n-probe", type=int, default=4000)
    ap.add_argument("--steps", default=None, help="Comma-separated step dir names (default: all)")
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--max-pad", type=int, default=96)
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    sys.path.insert(0, args.src_path)
    import jax, jax.numpy as jnp, h5py
    from navigation.imitation.contrastive.select_checkpoint_by_clearance_probe import (
        restore_params, infer_arch)
    from navigation.networks.student_policy_network import LIDARAttentionControlNetwork
    from navigation.imitation.contrastive import count_perturbation as cp

    ck_dir = args.checkpoints_dir.rstrip("/")
    if args.steps:
        steps = args.steps.split(",")
    else:
        steps = sorted(os.path.basename(p) for p in glob.glob(ck_dir + "/*")
                       if os.path.isdir(p) and os.path.basename(p).isdigit())
        if os.path.isdir(ck_dir + "/best"):
            steps.append("best")

    # ---- held-out probe set (build once) ----
    idx = cp.build_episode_obstacle_index(args.scenarios, args.dataset, args.max_pad)
    epis_obs, epis_mask, teid = idx["episode_obstacles"], idx["episode_active_mask"], idx["transition_episode_id"]
    with h5py.File(args.dataset, "r") as f:
        N = f["observations"].shape[0]; rng = np.random.default_rng(7)
        sel = np.sort(rng.choice(N, size=min(args.n_probe, N), replace=False))
        pos = np.asarray(f["robot_positions"][:][sel], np.float32)
        head = np.asarray(f["robot_headings"][:][sel], np.float32)
    eid = teid[sel]; op = epis_obs[eid]; mask = epis_mask[eid]

    near = np.full(len(sel), 10.0, np.float32)
    for i in range(len(sel)):
        a = op[i][mask[i]]
        if len(a):
            near[i] = float((np.linalg.norm(a - pos[i][None], axis=1) - args.obstacle_radius).min())
    if args.target != "nearest_obstacle_dist":
        raise SystemExit(f"target '{args.target}' not implemented (only nearest_obstacle_dist)")
    y = near

    cfg0 = infer_arch(ck_dir + "/best", restore_params(ck_dir + "/best"))
    shape_info, orient, stype = cp.make_circle_shape_arrays(args.max_pad)
    net = LIDARAttentionControlNetwork(num_lidar_beams=args.num_beams, normalize_pooling=True, **cfg0)
    _ray = lambda p, h, o: cp.raycast_scene(p, h, o, shape_info, orient, stype,
                                            num_beams=args.num_beams, max_range=args.max_range)
    ray_v = jax.jit(jax.vmap(_ray, in_axes=(0, 0, 0)))
    lid = []
    for i in range(0, len(sel), 1024):
        lid.append(np.asarray(ray_v(jnp.asarray(pos[i:i + 1024]), jnp.asarray(head[i:i + 1024]),
                                    jnp.asarray(op[i:i + 1024]))))
    lidar = np.clip(np.nan_to_num(np.concatenate(lid, 0), nan=1., posinf=1., neginf=1.), 0, 1).astype(np.float32)
    obs = np.concatenate([np.zeros((len(sel), cfg0["goal_dim"]), np.float32), lidar,
                          np.zeros((len(sel), cfg0["action_history_dim"]), np.float32)], 1)

    @jax.jit
    def emb(params, o):
        _, e = net.apply({"params": params}, o, return_embedding=True); return e

    def emb_all(params):
        out = []
        for i in range(0, len(obs), 2048):
            out.append(np.asarray(emb(params, jnp.asarray(obs[i:i + 2048]))))
        return np.concatenate(out, 0)

    print(f"probe set n={len(sel)}  target={args.target} "
          f"[min/mean/max]={y.min():.2f}/{y.mean():.2f}/{y.max():.2f}")
    print(f"{'step':>14} {'linR2(format)':>14} {'rbfR2(content)':>15} {'gap':>7}")
    rows = []
    for st in steps:
        ck = ck_dir + "/" + st
        if not os.path.isdir(ck):
            print(f"  skip {st}"); continue
        E = emb_all(restore_params(ck))
        lin = ridge_r2(E, y); rbf = kernel_ridge_r2(E, y)
        rows.append([st, lin, rbf])
        print(f"{st:>14} {lin:14.4f} {rbf:15.4f} {rbf - lin:7.3f}")
    json.dump(rows, open(args.output, "w"))
    print(f"wrote {args.output}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [int(r[0]) if r[0].isdigit() else -1 for r in rows]
        lins = [r[1] for r in rows]; rbfs = [r[2] for r in rows]
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        ax.plot(xs, lins, "o-", color="red", label="linear ridge R^2 (FORMAT)")
        ax.plot(xs, rbfs, "s-", color="tab:blue", label="RBF-kernel R^2 (CONTENT)")
        ax.fill_between(xs, lins, rbfs, color="0.85", label="content-minus-format gap")
        ax.set_xlabel("training step"); ax.set_ylabel(f"held-out R^2 ({args.target})")
        ax.set_title("Format-vs-content decodability erosion\n"
                     "linear decays + nonlinear flat = info RETAINED, axis WARPED (not lost)")
        ax.legend(); fig.tight_layout(); fig.savefig(args.plot)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
