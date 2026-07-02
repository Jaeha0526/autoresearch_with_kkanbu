"""probe_erosion_curve_over_training.py

WHEN during training does a competence form or erode? Runs a fixed linear-probe
target across a run's intermediate checkpoints and plots probe test-R^2 vs training
step, optionally against a reference checkpoint (e.g. a no-aux baseline's final).

Default target = nearest-obstacle clearance (the safety-relevant geometry), but any
of {min_beam, nearest_obstacle_dist, obstacle_count} via --target. Observations are
identical across all steps (re-raycast from eval-rollout poses), so the curve
isolates how the representation's decodability of the target changes over training.

Diagnoses: born-collapsed (R^2 low from the first checkpoint) vs gradual erosion vs
a late catastrophic collapse — and whether a BC-val-loss-selected `best/` checkpoint
sits in a collapsed regime (i.e. the selection metric is blind to the probed
competence).

REQUIRES the experiment's `src/` on PYTHONPATH (network + re-raycaster).

Usage:
  PYTHONPATH=<worktree>/src python probe_erosion_curve_over_training.py \
    --checkpoints-dir <run>/checkpoints  (contains step subdirs 000000050000/ ...) \
    --eval-dir <density_sweep_dir> --output <out.json> \
    [--ref-ckpt <baseline_best>] [--target nearest_obstacle_dist] \
    [--densities 0_01,0_02,0_04,0_08,0_12,0_16] [--per-density 300] [--plot <out.png>]

Applicable when: you have intermediate checkpoints and want to know the SHAPE of a
representational change over training (erosion vs born-collapsed), or to show that a
val-loss-selected checkpoint missed a peak in a closed-loop-relevant competence.
"""
import os, sys, json, argparse, importlib, re
import numpy as np


def restore_params(ckpt):
    import jax, orbax.checkpoint as ocp
    cp = ocp.PyTreeCheckpointer()
    im = cp.metadata(ckpt).item_metadata.tree
    ra = jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), im)
    d = cp.restore(ckpt, args=ocp.args.PyTreeRestore(restore_args=ra))
    p = d['params'] if isinstance(d, dict) and 'params' in d else d
    if 'params' in p:
        p = p['params']
    return p


def infer_arch(ckpt, params):
    info = {}
    for cand in (ckpt, os.path.dirname(os.path.dirname(ckpt)) + '/best'):
        bi = os.path.join(cand, 'best_info.json')
        if os.path.exists(bi):
            info = json.load(open(bi)); break
    fe = params.get('feature_extractor', params)
    goal_dim = int(np.asarray(fe['Dense_0']['kernel']).shape[0]) if 'Dense_0' in fe else int(info.get('obs_dim', 75)) - 64 - int(info.get('action_history_dim', 9))
    return dict(goal_dim=goal_dim,
                fusion_hidden_sizes=tuple(info.get('fusion_hidden_sizes', [512, 256, 128])),
                action_history_dim=int(info.get('action_history_dim', 9)),
                lidar_hidden_size=int(info.get('lidar_hidden_size', 64)),
                num_attention_heads=int(info.get('num_attention_heads', 4)),
                goal_hidden_sizes=tuple(info.get('goal_hidden_sizes', [64, 64])))


def ridge_r2(X, y, alpha=1.0, seed=0):
    rs = np.random.default_rng(seed); idx = rs.permutation(len(y)); ntr = int(0.7 * len(y))
    tr, te = idx[:ntr], idx[ntr:]
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-8
    Xtr = np.concatenate([(X[tr] - mu) / sd, np.ones((len(tr), 1))], 1)
    Xte = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1))], 1)
    ym = y[tr].mean(); A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]); A[-1, -1] -= alpha
    w = np.linalg.solve(A, Xtr.T @ (y[tr] - ym)); pred = Xte @ w + ym
    return float(1 - ((y[te] - pred) ** 2).sum() / (((y[te] - y[te].mean()) ** 2).sum() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints-dir', required=True)
    ap.add_argument('--eval-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--ref-ckpt', default=None)
    ap.add_argument('--target', default='nearest_obstacle_dist',
                    choices=['nearest_obstacle_dist', 'min_beam', 'obstacle_count'])
    ap.add_argument('--densities', default='0_01,0_02,0_04,0_08,0_12,0_16')
    ap.add_argument('--per-density', type=int, default=300)
    ap.add_argument('--max-obs-pad', type=int, default=300)
    ap.add_argument('--obstacle-radius', type=float, default=0.3)
    ap.add_argument('--raycaster-module', default='navigation.imitation.contrastive.count_perturbation')
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ.setdefault('JAX_SKIP_CUDA_CONSTRAINTS_CHECK', '1')
    import jax, jax.numpy as jnp
    from navigation.networks.student_policy_network import LIDARAttentionControlNetwork
    rc = importlib.import_module(args.raycaster_module)
    raycast_scene = rc.raycast_scene; make_circle_shape_arrays = rc.make_circle_shape_arrays

    steps = sorted([d for d in os.listdir(args.checkpoints_dir)
                    if re.fullmatch(r'\d+', d) and os.path.isdir(os.path.join(args.checkpoints_dir, d))],
                   key=int)
    assert steps, 'no numeric step checkpoints found'
    p0 = restore_params(os.path.join(args.checkpoints_dir, steps[0]))
    cfg = infer_arch(os.path.join(args.checkpoints_dir, steps[0]), p0)
    net = LIDARAttentionControlNetwork(num_lidar_beams=64, normalize_pooling=True, **cfg)
    shape_info, orientations, shape_types = make_circle_shape_arrays(args.max_obs_pad)

    @jax.jit
    def emb(params, obs):
        _, e = net.apply({'params': params}, obs, return_embedding=True); return e
    _ray = lambda p, h, o: raycast_scene(p, h, o, shape_info, orientations, shape_types, num_beams=64, max_range=10.0)
    ray_v = jax.jit(jax.vmap(_ray, in_axes=(0, 0, 0)))

    rng = np.random.default_rng(0)
    pos_l, head_l, op_l, near_l, cnt_l = [], [], [], [], []
    for d in args.densities.split(','):
        D = os.path.join(args.eval_dir, 'density', f'intensity_{d}')
        obsl = np.load(f'{D}/obstacle_positions.npy'); traj = np.load(f'{D}/trajectories.npy')
        nep = obsl.shape[0]; per_ep = max(1, args.per_density // nep)
        for ep in range(nep):
            op = obsl[ep]; active = (np.abs(op) < 100).all(1); na = int(active.sum())
            if na == 0:
                continue
            ao = op[active]; T = traj[ep]
            for t in rng.choice(np.arange(5, min(2990, T.shape[0] - 2)), size=per_ep, replace=False):
                pos = T[t]; dxy = T[t + 1] - T[t - 1]
                head = float(np.arctan2(dxy[1], dxy[0])) if np.linalg.norm(dxy) > 1e-4 else 0.0
                pos_l.append(pos); head_l.append(head); op_l.append(op)
                near_l.append(float((np.linalg.norm(ao - pos[None], axis=1) - args.obstacle_radius).min()))
                cnt_l.append(na)
    pos_a = jnp.asarray(np.array(pos_l, np.float32)); head_a = jnp.asarray(np.array(head_l, np.float32))
    op_a = jnp.asarray(np.array(op_l, np.float32)); N = pos_a.shape[0]
    lid = []
    for i in range(0, N, 1024):
        lid.append(np.asarray(ray_v(pos_a[i:i + 1024], head_a[i:i + 1024], op_a[i:i + 1024])))
    lidar = np.clip(np.nan_to_num(np.concatenate(lid, 0), nan=1., posinf=1., neginf=1.), 0, 1).astype(np.float32)
    obs = np.concatenate([np.zeros((N, cfg['goal_dim']), np.float32), lidar,
                          np.zeros((N, cfg['action_history_dim']), np.float32)], 1)
    y = {'nearest_obstacle_dist': np.array(near_l, np.float32), 'min_beam': lidar.min(1),
         'obstacle_count': np.array(cnt_l, np.float32)}[args.target]

    def emb_r2(params):
        out = []
        for i in range(0, N, 2048):
            out.append(np.asarray(emb(params, jnp.asarray(obs[i:i + 2048]))))
        return ridge_r2(np.concatenate(out, 0), y)

    curve = {}
    for s in steps:
        curve[int(s)] = emb_r2(restore_params(os.path.join(args.checkpoints_dir, s)))
        print(f'  step {int(s):>8}: {args.target} R^2 = {curve[int(s)]:.3f}')
    ref = None
    if args.ref_ckpt:
        ref = emb_r2(restore_params(args.ref_ckpt)); print(f'  ref: {ref:.3f}')
    out = {'target': args.target, 'curve': curve, 'ref_r2': ref, 'N': int(N)}
    json.dump(out, open(args.output, 'w'), indent=2)
    if args.plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        xs = sorted(curve); ys = [curve[x] for x in xs]
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        ax.plot(xs, ys, 'o-', color='#c0392b', label='probe R^2')
        if ref is not None:
            ax.axhline(ref, color='#27ae60', ls='--', label=f'ref={ref:.2f}')
        ax.set_xlabel('training step'); ax.set_ylabel(f'{args.target} probe R^2')
        ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(args.plot)
    print('saved', args.output)


if __name__ == '__main__':
    main()
