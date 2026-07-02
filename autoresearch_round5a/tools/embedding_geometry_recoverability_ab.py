"""embedding_geometry_recoverability_ab.py

Does a representation change (A vs B checkpoint) destroy or preserve the LINEAR
decodability of safety-relevant geometry from the policy's core embedding?

Feeds IDENTICAL re-raycast LIDAR observations (sampled from eval-rollout poses) to
two LIDAR-Attention BC/control checkpoints, extracts the post-fusion core embedding
via the param-free `return_embedding=True` tap, and trains matched linear ridge
probes measuring held-out test-R^2 recoverability of geometric targets:
  - min_beam clearance (overall proximal clearance)
  - front_min_beam (path-sector clearance)
  - nearest_obstacle_dist (Euclidean, edge)
  - obstacle_count
  - density_bin
plus a raw-LIDAR linear baseline and a per-density embedding-centroid cosine-collapse
metric (1.0 = embedding identical across densities = globally density-invariant).

This is the A/B-pair embedding-probe counterpart to
privileged_feature_recoverability_from_lidar.py (which probes a single LIDAR input).
Use it to test the coverage-vs-invariance question on any auxiliary-objective stream
(d08/d09) or any two matched students.

REQUIRES the experiment's `src/` on PYTHONPATH (provides
navigation.networks.student_policy_network and the re-raycaster). Per-stream the
re-raycaster lives in navigation.imitation.contrastive.count_perturbation
(raycast_scene); pass --raycaster-module to override.

Usage:
  PYTHONPATH=<worktree>/src python embedding_geometry_recoverability_ab.py \
    --ckpt-a <best_ckpt_A> --ckpt-b <best_ckpt_B> \
    --eval-dir <density_sweep_dir_with_intensity_*_rollouts> \
    --output <out.json> [--label-a aux --label-b noaux] [--per-density 600]
    [--densities 0_01,0_02,0_04,0_08,0_12,0_16] [--plot <out.png>]

`--eval-dir` must contain `density/intensity_<D>/{obstacle_positions,trajectories}.npy`
(the standard V5 evaluator layout) for the listed densities; poses come from there.

Applicable when: explaining WHY an A/B representation result moved at the embedding
level — does an auxiliary/regularizer strip a safety-relevant geometric feature
(clearance/nearest-obstacle) the policy needs, vs a matched baseline.
"""
import os, sys, json, argparse, importlib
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
    """Infer LIDARAttentionControlNetwork config from best_info.json + param shapes."""
    info = {}
    bi = os.path.join(ckpt, 'best_info.json')
    if os.path.exists(bi):
        info = json.load(open(bi))
    fe = params.get('feature_extractor', params)
    goal_dim = int(np.asarray(fe['Dense_0']['kernel']).shape[0]) if 'Dense_0' in fe else int(info.get('obs_dim', 75)) - 64 - int(info.get('action_history_dim', 0))
    return dict(
        goal_dim=goal_dim,
        fusion_hidden_sizes=tuple(info.get('fusion_hidden_sizes', [512, 256, 128])),
        action_history_dim=int(info.get('action_history_dim', 9)),
        lidar_hidden_size=int(info.get('lidar_hidden_size', 64)),
        num_attention_heads=int(info.get('num_attention_heads', 4)),
        goal_hidden_sizes=tuple(info.get('goal_hidden_sizes', [64, 64])),
    )


def ridge_r2(X, y, alpha=1.0, seed=0):
    rs = np.random.default_rng(seed)
    idx = rs.permutation(len(y)); ntr = int(0.7 * len(y))
    tr, te = idx[:ntr], idx[ntr:]
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-8
    Xtr = np.concatenate([(X[tr] - mu) / sd, np.ones((len(tr), 1))], 1)
    Xte = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1))], 1)
    ym = y[tr].mean()
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]); A[-1, -1] -= alpha
    w = np.linalg.solve(A, Xtr.T @ (y[tr] - ym))
    pred = Xte @ w + ym
    return float(1 - ((y[te] - pred) ** 2).sum() / (((y[te] - y[te].mean()) ** 2).sum() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-a', required=True)
    ap.add_argument('--ckpt-b', required=True)
    ap.add_argument('--eval-dir', required=True, help='density-sweep dir with density/intensity_*/ rollouts')
    ap.add_argument('--output', required=True)
    ap.add_argument('--label-a', default='A'); ap.add_argument('--label-b', default='B')
    ap.add_argument('--densities', default='0_01,0_02,0_04,0_08,0_12,0_16')
    ap.add_argument('--per-density', type=int, default=600)
    ap.add_argument('--max-obs-pad', type=int, default=300)
    ap.add_argument('--obstacle-radius', type=float, default=0.3)
    ap.add_argument('--raycaster-module', default='navigation.imitation.contrastive.count_perturbation')
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    os.environ.setdefault('JAX_SKIP_CUDA_CONSTRAINTS_CHECK', '1')
    import jax, jax.numpy as jnp
    from navigation.networks.student_policy_network import LIDARAttentionControlNetwork
    rc = importlib.import_module(args.raycaster_module)
    raycast_scene = rc.raycast_scene; make_circle_shape_arrays = rc.make_circle_shape_arrays

    DENS = args.densities.split(',')
    pa = restore_params(args.ckpt_a); pb = restore_params(args.ckpt_b)
    cfg = infer_arch(args.ckpt_a, pa)
    net = LIDARAttentionControlNetwork(num_lidar_beams=64, normalize_pooling=True, **cfg)
    shape_info, orientations, shape_types = make_circle_shape_arrays(args.max_obs_pad)

    @jax.jit
    def emb(params, obs):
        _, e = net.apply({'params': params}, obs, return_embedding=True); return e
    _ray = lambda p, h, o: raycast_scene(p, h, o, shape_info, orientations, shape_types, num_beams=64, max_range=10.0)
    ray_v = jax.jit(jax.vmap(_ray, in_axes=(0, 0, 0)))

    rng = np.random.default_rng(0)
    pos_l, head_l, op_l, near_l, cnt_l, dens_l = [], [], [], [], [], []
    for di, d in enumerate(DENS):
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
                cnt_l.append(na); dens_l.append(di)
    pos_a = jnp.asarray(np.array(pos_l, np.float32)); head_a = jnp.asarray(np.array(head_l, np.float32))
    op_a = jnp.asarray(np.array(op_l, np.float32)); N = pos_a.shape[0]
    lid = []
    for i in range(0, N, 1024):
        lid.append(np.asarray(ray_v(pos_a[i:i + 1024], head_a[i:i + 1024], op_a[i:i + 1024])))
    lidar = np.clip(np.nan_to_num(np.concatenate(lid, 0), nan=1., posinf=1., neginf=1.), 0, 1).astype(np.float32)
    obs = np.concatenate([np.zeros((N, cfg['goal_dim']), np.float32), lidar,
                          np.zeros((N, cfg['action_history_dim']), np.float32)], 1)

    def get_emb(params):
        out = []
        for i in range(0, N, 2048):
            out.append(np.asarray(emb(params, jnp.asarray(obs[i:i + 2048]))))
        return np.concatenate(out, 0)
    EA = get_emb(pa); EB = get_emb(pb)
    k = 64 // 8
    dens_arr = np.array(dens_l)
    targets = {
        'min_beam_clearance': lidar.min(1),
        'front_min_beam': np.concatenate([lidar[:, :k], lidar[:, -k:]], 1).min(1),
        'nearest_obstacle_dist': np.array(near_l, np.float32),
        'obstacle_count': np.array(cnt_l, np.float32),
        'density_bin': dens_arr.astype(np.float32),
    }
    res = {'N': int(N), 'label_a': args.label_a, 'label_b': args.label_b, 'probe_r2': {}}
    for name, y in targets.items():
        res['probe_r2'][name] = {args.label_a: ridge_r2(EA, y), args.label_b: ridge_r2(EB, y),
                                 'raw_lidar': ridge_r2(lidar, y)}

    def cos_collapse(E):
        C = np.array([E[dens_arr == i].mean(0) for i in range(len(DENS))])
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
        S = Cn @ Cn.T; iu = np.triu_indices(len(C), 1); return float(S[iu].mean())
    res['density_centroid_cosine'] = {args.label_a: cos_collapse(EA), args.label_b: cos_collapse(EB)}
    res['emb_abs_mean'] = {args.label_a: float(np.abs(EA).mean()), args.label_b: float(np.abs(EB).mean())}
    json.dump(res, open(args.output, 'w'), indent=2)
    print(json.dumps(res['probe_r2'], indent=2))
    print('density_centroid_cosine', res['density_centroid_cosine'])

    if args.plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        names = list(targets); x = np.arange(len(names)); w = 0.27
        a = [res['probe_r2'][n][args.label_a] for n in names]
        b = [res['probe_r2'][n][args.label_b] for n in names]
        r = [res['probe_r2'][n]['raw_lidar'] for n in names]
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        ax.bar(x - w, a, w, label=args.label_a, color='#c0392b')
        ax.bar(x, b, w, label=args.label_b, color='#27ae60')
        ax.bar(x + w, r, w, label='raw LIDAR', color='#7f8c8d')
        ax.set_xticks(x); ax.set_xticklabels([n.replace('_', '\n') for n in names], fontsize=8)
        ax.set_ylabel('linear-probe test R^2'); ax.legend(); plt.tight_layout(); plt.savefig(args.plot)
    print('saved', args.output)


if __name__ == '__main__':
    main()
