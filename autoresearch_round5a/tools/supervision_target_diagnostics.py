"""supervision_target_diagnostics.py — is my imitation/BC target learnable, and is it the RIGHT label?

Two honest sub-diagnostics for ANY imitation / behavioral-cloning stream (pil_control, pil_trajectory,
offline_rl, ...). Promoted from pil_trajectory-B4 mechanism analysis (kkanbu-directed). The pair answers
one question in two sequential stages — run `oracle` first; `swap` only means something if the target IS
in the input:

  MODE `oracle`  (INPUT-SEPARABILITY ORACLE):
      Fit a FREE-CAPACITY oracle (kNN regressor + linear Ridge) from the policy's EXACT input to the
      supervision target on a subset of interest. Reports ceiling R^2 (how much of the target variance is
      a function of what the policy can see) + kNN LABEL-MIXING (for the "positive"/large-magnitude-target
      samples, what fraction of their nearest input-neighbors carry a near-zero / opposite label). Low
      ceiling R^2 + high label-mixing => the target is aliased / not recoverable from the input.

  MODE `swap`  (SWAP-TARGET CONTROL):
      Hold the policy input FIXED and swap the imitation target for a TASK-DERIVED target (supplied by a
      pluggable target fn — default: a LIDAR-ring clearance-optimal lateral offset). Compares kNN R^2 of
      the imitation target vs the task target from the identical input, and measures SIGN-AGREEMENT between
      the expert's imitation label and the task-optimal direction. If the task target is recoverable (R^2
      jumps) while the imitation target isn't, the input is NOT blind — the expert LABEL is the wrong /
      partly-arbitrary label (imitating something uncorrelated with the task objective).

Why it generalizes: it strips the "the policy just couldn't see it (coverage)" vs "the demonstrator's
label was arbitrary" confound, so any surviving signal has a clean interpretation. That is the core
control for diagnosing a FALSIFIED imitation experiment where the head "senses but commits".

------------------------------------------------------------------------------------------------------
This reference implementation is wired for the pil_trajectory NUDGE-head setup (frozen B0 core plan +
64-beam LIDAR ring -> lateral corrective delta at a pure-pursuit lookahead waypoint). For a different
stream, replace `build_input_and_targets()` with your stream's (input, imitation_target, task_target)
builder; the diagnostic core (`oracle_diagnostic`, `swap_diagnostic`) is stream-agnostic (numpy in).

CLI:
  python supervision_target_diagnostics.py --mode {oracle,swap,both} \
     --dataset <traj.hdf5> --checkpoint <core_best_dir> --output <out.json> \
     [--nrows 1200000] [--nsamp 50000] [--gate-threshold 0.5] [--lookahead 3] [--pos-threshold 0.30]
(--eval-dir is accepted but unused: this is a TRAINING-DATA/label diagnostic, not an eval-sweep consumer.)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json, sys
import numpy as np


# --------------------------- stream-agnostic diagnostic core ---------------------------
def _knn_r2(X, y, k=15, split=0.8):
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.metrics import r2_score
    n = int(split * len(X))
    m = KNeighborsRegressor(n_neighbors=k, n_jobs=4).fit(X[:n], y[:n])
    return float(r2_score(y[n:], m.predict(X[n:])))


def _ridge_r2(X, y, alpha=10.0, split=0.8):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    n = int(split * len(X))
    m = Ridge(alpha=alpha).fit(X[:n], y[:n])
    return float(r2_score(y[n:], m.predict(X[n:])))


def oracle_diagnostic(X, y, pos_threshold=0.30, near0=0.05, nn_cap=30000):
    """INPUT-SEPARABILITY ORACLE. X: (N,D) standardized policy input. y: (N,) supervision target."""
    from sklearn.neighbors import NearestNeighbors
    out = dict(n=int(len(y)), var_target=float(np.var(y)),
               frac_positive=float(np.mean(np.abs(y) >= pos_threshold)),
               frac_near0=float(np.mean(np.abs(y) < near0)),
               ridge_R2=_ridge_r2(X, y), knn15_R2=_knn_r2(X, y))
    m = min(nn_cap, len(y)); Xn, yn = X[:m], y[:m]
    pos = np.where(np.abs(yn) >= pos_threshold)[0]
    if len(pos):
        nn = NearestNeighbors(n_neighbors=11, n_jobs=4).fit(Xn)
        _, ind = nn.kneighbors(Xn[pos]); nb = np.abs(yn[ind[:, 1:]])
        out["knn_pos_neighbor_frac_near0"] = float(np.mean(nb < near0))
        out["knn_pos_neighbor_frac_positive"] = float(np.mean(nb >= pos_threshold))
        out["knn_pos_neighbor_mean_abs_target"] = float(np.mean(nb))
    return out


def swap_diagnostic(X, imit_target, task_target, task_dir, meaningful=0.10, pos_threshold=0.30):
    """SWAP-TARGET CONTROL. task_dir: sign of the task-optimal direction per sample."""
    out = dict(kNN_R2_imitation_target=_knn_r2(X, imit_target),
               kNN_R2_task_target=_knn_r2(X, task_target))
    mm = np.abs(imit_target) >= meaningful
    out["n_meaningful"] = int(mm.sum())
    out["expert_agrees_with_task_dir_frac"] = float(np.mean(np.sign(imit_target[mm]) == task_dir[mm])) if mm.sum() else None
    pc = np.abs(imit_target) >= pos_threshold
    out["expert_agrees_with_task_dir_frac_on_positive"] = float(np.mean(np.sign(imit_target[pc]) == task_dir[pc])) if pc.sum() else None
    return out


# --------------------------- pil_trajectory nudge-head builder (reference) ---------------------------
def build_input_and_targets(dataset, checkpoint, nrows, nsamp, gate_thr, lookahead, worktree_src):
    import h5py, jax, jax.numpy as jnp
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, worktree_src)
    from navigation.networks.student_policy_network import TrajectoryPolicyNetwork, create_nudged_trajectory_policy
    from orbax import checkpoint as ocp
    CORE_OBS_DIM, GD, NB, H, DMAX, HALF = 66, 2, 64, 10, 1.0, 8

    def restore(b):
        c = ocp.PyTreeCheckpointer()
        try:
            return c.restore(b)["params"]
        except (ValueError, TypeError):
            sh = jax.sharding.SingleDeviceSharding(jax.devices()[0]); md = c.metadata(b); im = getattr(md, "item_metadata", md)
            ra = jax.tree_util.tree_map(lambda _m: ocp.ArrayRestoreArgs(sharding=sh), im, is_leaf=lambda x: hasattr(x, "shape"))
            return c.restore(b, restore_args=ra)["params"]

    with h5py.File(dataset, "r") as f:
        obs = np.asarray(f["observations"][:nrows, :CORE_OBS_DIM], dtype=np.float32)
        traj = np.asarray(f["trajectories"][:nrows], dtype=np.float32)
    net, _ = create_nudged_trajectory_policy(jax.random.PRNGKey(0), obs_size=CORE_OBS_DIM)
    core = TrajectoryPolicyNetwork(hidden_layer_sizes=(512, 256, 128), trajectory_horizon=H, scale_outputs=True, trajectory_scale=5.0)
    cp = restore(checkpoint)["params"]["core"]
    lidar = obs[:, GD:GD + NB]
    gate = np.concatenate([np.asarray(jax.jit(net.danger_gate)(jnp.asarray(lidar[i:i + 65536]))) for i in range(0, len(obs), 65536)])
    oi = np.where(gate > gate_thr)[0]; sel = np.random.RandomState(1).choice(oi, min(nsamp, len(oi)), replace=False)
    obs_s, traj_s, gate_s, lid_s = obs[sel], traj[sel], gate[sel], lidar[sel]
    plan = np.concatenate([np.asarray(jax.jit(lambda o: core.apply({"params": cp}, o))(jnp.asarray(obs_s[i:i + 65536]))) for i in range(0, len(obs_s), 65536)])
    core_lat = plan.reshape(-1, H, 2)[:, lookahead, 1]; expert_lat = traj_s.reshape(-1, H, 2)[:, lookahead, 1]
    imit = (gate_s * np.clip(expert_lat - core_lat, -DMAX, DMAX)).astype(np.float32)
    asym = lid_s[:, 1:HALF + 1].min(1) - lid_s[:, NB - HALF:NB].min(1)   # >0 => open on left(+y)
    task = (gate_s * np.clip(asym * DMAX / (np.abs(asym).mean() + 1e-6), -DMAX, DMAX)).astype(np.float32)
    task_dir = np.sign(asym)
    X = StandardScaler().fit_transform(np.concatenate([plan, lid_s], axis=1).astype(np.float32))
    return X, imit, task, task_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["oracle", "swap", "both"], default="both")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", required=True, help="frozen core-plan checkpoint (best/ dir)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--eval-dir", default=None, help="(accepted for interface compat; unused by this diagnostic)")
    ap.add_argument("--nrows", type=int, default=1_200_000)
    ap.add_argument("--nsamp", type=int, default=50000)
    ap.add_argument("--gate-threshold", type=float, default=0.5)
    ap.add_argument("--lookahead", type=int, default=3)
    ap.add_argument("--pos-threshold", type=float, default=0.30)
    ap.add_argument("--worktree-src", default=None,
                    help="path to a pil_trajectory worktree src/ (for the nudge-head reference builder)")
    args = ap.parse_args()
    src = args.worktree_src or os.path.join(os.getcwd(), "src")
    X, imit, task, task_dir = build_input_and_targets(
        args.dataset, args.checkpoint, args.nrows, args.nsamp, args.gate_threshold, args.lookahead, src)
    res = {"mode": args.mode, "n": int(len(X)), "input_dim": int(X.shape[1])}
    if args.mode in ("oracle", "both"):
        res["oracle"] = oracle_diagnostic(X, imit, pos_threshold=args.pos_threshold)
    if args.mode in ("swap", "both"):
        res["swap"] = swap_diagnostic(X, imit, task, task_dir, pos_threshold=args.pos_threshold)
    print(json.dumps(res, indent=2))
    json.dump(res, open(args.output, "w"), indent=2)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
