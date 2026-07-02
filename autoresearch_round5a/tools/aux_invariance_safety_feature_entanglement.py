"""aux_invariance_safety_feature_entanglement.py

Is an auxiliary INVARIANCE objective geometrically ENTANGLED with the safety-relevant
feature the policy needs — i.e. fundamentally incompatible at the DATA level — or does
it merely share a gradient budget (fixable by decouple / down-weight / schedule)?

For contrastive / invariance auxiliaries (d08/d09 family) the projection head is
usually dropped at checkpoint save, but the invariance TARGET is fully reconstructible:
"anchor (unperturbed view) and positive (perturbed view) must map to the same
embedding". This tool reconstructs that target WITHOUT retraining:

  1. On a HEALTHY embedding (e.g. the no-aux baseline that still encodes the feature),
     fit a linear probe axis w for the safety feature (default: nearest-obstacle
     clearance) -> unit direction ŵ.
  2. Build paired (anchor, perturbed-positive) observations from the same poses
     (perturbation = the stream's own augmentation, e.g. count_perturbation.perturb_
     obstacle_count), and compute the embedding displacement Δe = e(anchor) − e(positive)
     that InfoNCE drives to zero (standardized embedding space).
  3. Measure (a) mean |Δfeature| actually induced by the perturbation, (b) the fraction
     of Δe energy lying along ŵ, and (c) corr(Δe·ŵ, Δfeature).

Verdict:
  - corr(Δe·ŵ, Δfeature) HIGH  => the invariance target's component along the feature
    axis faithfully encodes the feature change, so forcing invariance zeroes the
    feature => DATA-LEVEL entanglement. If frac-along-energy is SMALL, the entangled
    slice is narrow/identifiable => fixable by a FEATURE-PRESERVING perturbation
    (perturb only non-critical elements so Δfeature->0).
  - corr LOW / near-orthogonal => invariance and feature coexist; the loss merely
    out-competes on magnitude => fixable by down-weight / schedule / stop-grad.

REQUIRES the experiment's `src/` on PYTHONPATH (network + raycaster + perturbation).

Usage:
  PYTHONPATH=<worktree>/src python aux_invariance_safety_feature_entanglement.py \
    --healthy-ckpt <noaux_best> --eval-dir <density_sweep_dir> --output <out.json> \
    [--aux-ckpt <aux_best>] [--perturb-density 0_04] [--n-pairs 1500] [--plot <out.png>]

Applicable when: deciding whether an invariance-auxiliary stream's failure is a
fixable scheduling/decoupling issue or a fundamental data-construction conflict —
the d08/d09 design verdict.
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
    info = {}
    bi = os.path.join(ckpt, 'best_info.json')
    if os.path.exists(bi):
        info = json.load(open(bi))
    fe = params.get('feature_extractor', params)
    goal_dim = int(np.asarray(fe['Dense_0']['kernel']).shape[0]) if 'Dense_0' in fe else int(info.get('obs_dim', 75)) - 64 - int(info.get('action_history_dim', 9))
    return dict(goal_dim=goal_dim,
                fusion_hidden_sizes=tuple(info.get('fusion_hidden_sizes', [512, 256, 128])),
                action_history_dim=int(info.get('action_history_dim', 9)),
                lidar_hidden_size=int(info.get('lidar_hidden_size', 64)),
                num_attention_heads=int(info.get('num_attention_heads', 4)),
                goal_hidden_sizes=tuple(info.get('goal_hidden_sizes', [64, 64])))


def fit_probe(X, y, alpha=1.0):
    mu = X.mean(0); sd = X.std(0) + 1e-8; Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((len(X), 1))], 1)
    A = Xb.T @ Xb + alpha * np.eye(Xb.shape[1]); A[-1, -1] -= alpha
    w = np.linalg.solve(A, Xb.T @ (y - y.mean()))
    return w[:-1], mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--healthy-ckpt', required=True, help='baseline ckpt whose embedding still encodes the feature')
    ap.add_argument('--eval-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--aux-ckpt', default=None, help='optional collapsed-aux ckpt for contrast')
    ap.add_argument('--perturb-density', default='0_04', help='density whose scenes to perturb (training density)')
    ap.add_argument('--n-pairs', type=int, default=1500)
    ap.add_argument('--max-obs-pad', type=int, default=300)
    ap.add_argument('--obstacle-radius', type=float, default=0.3)
    ap.add_argument('--frac-max', type=float, default=0.5)
    ap.add_argument('--raycaster-module', default='navigation.imitation.contrastive.count_perturbation')
    ap.add_argument('--perturb-fn', default='perturb_obstacle_count')
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ.setdefault('JAX_SKIP_CUDA_CONSTRAINTS_CHECK', '1')
    import jax, jax.numpy as jnp
    from navigation.networks.student_policy_network import LIDARAttentionControlNetwork
    rc = importlib.import_module(args.raycaster_module)
    raycast_scene = rc.raycast_scene; make_circle_shape_arrays = rc.make_circle_shape_arrays
    perturb = getattr(rc, args.perturb_fn)

    ph = restore_params(args.healthy_ckpt); cfg = infer_arch(args.healthy_ckpt, ph)
    net = LIDARAttentionControlNetwork(num_lidar_beams=64, normalize_pooling=True, **cfg)
    shape_info, orientations, shape_types = make_circle_shape_arrays(args.max_obs_pad)

    @jax.jit
    def emb(params, obs):
        _, e = net.apply({'params': params}, obs, return_embedding=True); return e
    _ray = lambda p, h, o: raycast_scene(p, h, o, shape_info, orientations, shape_types, num_beams=64, max_range=10.0)
    ray_v = jax.jit(jax.vmap(_ray, in_axes=(0, 0, 0)))

    D = os.path.join(args.eval_dir, 'density', f'intensity_{args.perturb_density}')
    obsl = np.load(f'{D}/obstacle_positions.npy'); traj = np.load(f'{D}/trajectories.npy')
    nep = obsl.shape[0]; per_ep = max(1, args.n_pairs // nep)
    rg = np.random.default_rng(7); key = jax.random.PRNGKey(7); ki = 0
    posp, headp, opA, opP, nA, nP = [], [], [], [], [], []
    for ep in range(nep):
        op = obsl[ep]; active = (np.abs(op) < 100).all(1); na = int(active.sum())
        if na == 0:
            continue
        ao = op[active]; T = traj[ep]; am = jnp.asarray(active); opj = jnp.asarray(op)
        for t in rg.choice(np.arange(5, min(2990, T.shape[0] - 2)), size=per_ep, replace=False):
            pos = T[t]; dxy = T[t + 1] - T[t - 1]
            head = float(np.arctan2(dxy[1], dxy[0])) if np.linalg.norm(dxy) > 1e-4 else 0.0
            kk = jax.random.fold_in(key, ki); ki += 1
            opp = np.asarray(perturb(opj, am, jnp.int32(na), kk, frac_max=args.frac_max))
            actp = (np.abs(opp) < 100).all(1)
            posp.append(pos); headp.append(head); opA.append(op); opP.append(opp)
            nA.append(float((np.linalg.norm(ao - pos[None], axis=1) - args.obstacle_radius).min()))
            aop = opp[actp]
            nP.append(float((np.linalg.norm(aop - pos[None], axis=1) - args.obstacle_radius).min()) if actp.sum() > 0 else 10.0)
    posp = np.array(posp, np.float32); headp = np.array(headp, np.float32)
    opA = np.array(opA, np.float32); opP = np.array(opP, np.float32)
    nA = np.array(nA, np.float32); nP = np.array(nP, np.float32)

    def ray_obs(pos, head, op):
        n = len(pos); out = []
        for i in range(0, n, 1024):
            out.append(np.asarray(ray_v(jnp.asarray(pos[i:i + 1024]), jnp.asarray(head[i:i + 1024]), jnp.asarray(op[i:i + 1024]))))
        lidar = np.clip(np.nan_to_num(np.concatenate(out, 0), nan=1., posinf=1., neginf=1.), 0, 1).astype(np.float32)
        return np.concatenate([np.zeros((n, cfg['goal_dim']), np.float32), lidar,
                               np.zeros((n, cfg['action_history_dim']), np.float32)], 1)
    obsA = ray_obs(posp, headp, opA); obsPos = ray_obs(posp, headp, opP)

    def emb_all(params, obs):
        out = []
        for i in range(0, len(obs), 2048):
            out.append(np.asarray(emb(params, jnp.asarray(obs[i:i + 2048]))))
        return np.concatenate(out, 0)

    def entangle(params):
        EA = emb_all(params, obsA); EP = emb_all(params, obsPos)
        wv, mu, sd = fit_probe(EA, nA); wn = wv / (np.linalg.norm(wv) + 1e-8)
        dE = ((EA - mu) / sd) - ((EP - mu) / sd)
        dfeat = nA - nP; proj = dE @ wn
        frac = float((proj ** 2).mean() / ((dE ** 2).sum(1).mean() + 1e-12))
        corr = float(np.corrcoef(proj, dfeat)[0, 1])
        return frac, corr, proj, dfeat
    fh, ch, proj, dfeat = entangle(ph)
    out = {'perturb_density': args.perturb_density, 'n_pairs': int(len(nA)),
           'mean_abs_dfeature': float(np.abs(nA - nP).mean()),
           'healthy': {'frac_energy_along_feature_axis': fh, 'corr_disp_vs_dfeature': ch}}
    if args.aux_ckpt:
        pa = restore_params(args.aux_ckpt); fa, ca, _, _ = entangle(pa)
        out['aux'] = {'frac_energy_along_feature_axis': fa, 'corr_disp_vs_dfeature': ca}
    json.dump(out, open(args.output, 'w'), indent=2)
    print(json.dumps(out, indent=2))
    if args.plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        ax.scatter(dfeat, proj, s=5, alpha=.3, color='#2980b9')
        ax.set_xlabel('Δfeature (anchor − positive)'); ax.set_ylabel('Δe · ŵ (feature-axis displacement)')
        ax.set_title(f'invariance target vs feature axis: corr={ch:.2f}, frac_along={fh:.3f}')
        ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(args.plot)
    print('saved', args.output)


if __name__ == '__main__':
    main()
