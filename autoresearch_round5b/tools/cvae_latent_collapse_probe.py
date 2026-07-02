"""CVAE / distributional-head latent diagnostic.

Answers the two questions every multimodal-head experiment needs to separate:
  (1) TRAIN-TIME posterior collapse?  Run the train-only encoder over (obs, GT-target)
      pairs and report per-latent-dim KL(q(z|x,y)||N(0,I)), active-unit count, and the
      near-obstacle vs open split. KL->0 => latent is dead (fix is training-side:
      beta/free-bits schedule). Appreciable KL => latent is learned (look downstream).
  (2) EVAL-TIME mode-averaging?  Decode at z=0 (prior mean, what the unified evaluator
      invokes) and at K prior samples z~N(0,I). Report whether the decoder USES z
      (per-input output std across samples), whether z=0 == mean-over-samples (i.e. the
      committed path is literally the conditional mean), and how often the samples carry
      genuine bimodality (e.g. left/right sign-spanning on a chosen lateral coordinate).

Built for pil_trajectory-B1 (ACT-style CVAE waypoint head). Generic over any flax module
that exposes `_core`, `_decode`, `encode` methods and a `latent_dim` (the CVAE family in
src/navigation/networks/student_policy_network.py). For pil_trajectory the targets are
20-D waypoints [x1,y1,...,x10,y10]; --lateral-stride/--lateral-offset pick the lateral
coordinate used for the bimodality test (default y = index 1, stride 2).

INPUT : a trained best/ checkpoint (orbax) + an HDF5 with 'observations' and a target
        dataset key (default 'trajectories').
OUTPUT: a JSON report (--output) + stdout summary.

Example:
  python cvae_latent_collapse_probe.py \
    --ckpt .../training/seed_1/.../checkpoints/best \
    --dataset .../v3_clean_trajectory_v2.hdf5 \
    --output cvae_probe.json --latent-dim 8 --obs-dim 66

CPU-only is fine (set JAX_PLATFORMS=cpu). ~1-2 min for N=60k, M=2k, K=64.
"""
import argparse, json, numpy as np, h5py
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp


def restore_params(ckpt):
    """Restore flax params from an orbax best/ dir, forcing numpy leaves (no sharding
    needed -> works on CPU). Returns {'params': ...} ready for module.apply."""
    c = ocp.PyTreeCheckpointer()
    im = c.metadata(ckpt).item_metadata
    ra = jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), im)
    data = c.restore(ckpt, args=ocp.args.PyTreeRestore(restore_args=ra))
    params = data['params'] if (isinstance(data, dict) and 'params' in data) else data
    if isinstance(params, dict) and 'params' in params:
        params = params['params']
    return {'params': jax.tree_util.tree_map(jnp.asarray, params)}


def build_network(latent_dim, obs_dim):
    from navigation.networks.student_policy_network import create_cvae_trajectory_policy
    net, _ = create_cvae_trajectory_policy(
        jax.random.PRNGKey(0), obs_size=obs_dim, latent_dim=latent_dim,
        fusion_hidden_sizes=(512, 256, 128), encoder_hidden_sizes=(256, 128),
        decoder_hidden_sizes=(128,))
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to checkpoints/best dir")
    ap.add_argument("--dataset", required=True, help="HDF5 with observations + targets")
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-key", default="trajectories")
    ap.add_argument("--latent-dim", type=int, default=8)
    ap.add_argument("--obs-dim", type=int, default=66)
    ap.add_argument("--goal-dim", type=int, default=2, help="prefix dims before LIDAR")
    ap.add_argument("--n-encoder", type=int, default=60000, help="pairs for the KL probe")
    ap.add_argument("--m-decode", type=int, default=2000, help="cluttered obs for z-sweep")
    ap.add_argument("--k-samples", type=int, default=64)
    ap.add_argument("--lateral-stride", type=int, default=2)
    ap.add_argument("--lateral-offset", type=int, default=1,
                    help="index of the lateral coord in the target vector for bimodality")
    args = ap.parse_args()

    pp = restore_params(args.ckpt)
    net = build_network(args.latent_dim, args.obs_dim)

    with h5py.File(args.dataset, 'r') as f:
        total = f['observations'].shape[0]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(total, size=min(args.n_encoder, total), replace=False))
        obs = f['observations'][idx].astype(np.float32)
        tgt = f[args.target_key][idx].astype(np.float32)

    # ---- (1) posterior KL ----
    mus, lvs = [], []
    for i in range(0, len(obs), 4096):
        mu, lv = net.apply(pp, jnp.asarray(obs[i:i+4096]), jnp.asarray(tgt[i:i+4096]),
                           method=net.encode)
        mus.append(np.asarray(mu)); lvs.append(np.asarray(lv))
    mu = np.concatenate(mus); logvar = np.concatenate(lvs)
    kl = 0.5 * (mu**2 + np.exp(logvar) - logvar - 1.0)
    kl_dim = kl.mean(axis=0)
    min_lidar = obs[:, args.goal_dim:].min(axis=1)
    near = min_lidar < np.percentile(min_lidar, 20)
    openf = min_lidar > np.percentile(min_lidar, 80)

    # ---- (2) decoder z-sensitivity / mode-averaging ----
    order = np.argsort(min_lidar)[:args.m_decode]
    obc = jnp.asarray(obs[order]); tgc = tgt[order]
    core = net.apply(pp, obc, method=net._core)
    wp0 = np.asarray(net.apply(pp, core, jnp.zeros((len(order), args.latent_dim)),
                               method=net._decode))
    zs = jax.random.normal(jax.random.PRNGKey(7), (args.k_samples, len(order), args.latent_dim))
    samp = np.stack([np.asarray(net.apply(pp, core, zs[k], method=net._decode))
                     for k in range(args.k_samples)])
    per_in_std = samp.std(axis=0).mean(axis=1)
    z0_minus_mean = np.abs(wp0 - samp.mean(axis=0)).mean(axis=1)
    lat = samp[..., args.lateral_offset::args.lateral_stride]   # (K,M,nlat)
    term = lat[..., -1]
    spans_both = ((term.min(axis=0) < -0.1) & (term.max(axis=0) > 0.1)).mean()

    out = {
        "encoder_kl": {
            "n": int(len(obs)), "kl_total": float(kl_dim.sum()),
            "kl_per_dim": kl_dim.tolist(),
            "active_units_gt0.1": int((kl_dim > 0.1).sum()),
            "kl_near_obstacle": float(kl[near].mean(axis=0).sum()),
            "kl_open": float(kl[openf].mean(axis=0).sum()),
            "collapsed": bool(kl_dim.sum() < 0.1),
        },
        "decoder_zsweep": {
            "m": int(len(order)), "k": int(args.k_samples),
            "uses_z_perinput_std_mean": float(per_in_std.mean()),
            "z0_minus_meanz_mean": float(z0_minus_mean.mean()),
            "frac_bimodal_termsign": float(spans_both),
            "z0_is_conditional_mean": bool(z0_minus_mean.mean() < 0.1),
        },
    }
    json.dump(out, open(args.output, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("\nwrote", args.output)


if __name__ == "__main__":
    main()
