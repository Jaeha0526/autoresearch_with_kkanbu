"""Receptive-field / GLOBAL-vs-LOCAL mixing probe for non-pooling LIDAR control
students (d08/d09 family: architecture_type in {lidar_attention, lidar_circular_cnn}).

Promoted from the d08-B3 necessity ablation. Answers: does a head's 64-D UNPOOLED
per-beam channel mix information GLOBALLY across the ring (attention's content-based
all-beam mixing) or only LOCALLY (a circular conv's bounded receptive field)? For
each supplied checkpoint it computes, on sampled demo obs:

  (1) per-beam-channel receptive field: J[i,j] = d(profile_i)/d(lidar_j), averaged
      |.| over obs -> (NB x NB). Reports the ring-distance influence SPREAD and the
      fraction of influence mass within +/-`--rf` beams. A LOCAL conv confines ~100%
      of mass within its receptive field (small spread); attention's content-based
      mixing places mass globally (large spread, vertical-stripe heatmap).
  (2) LIDAR->vyaw influence map: mean/max |d(vyaw)/d(lidar_j)| (sharp structured
      peak = proximity-scaled steering; flat-and-weak = dead steering channel).

Optional N-panel heatmap of mean |J_profile| per checkpoint.

On d08-B3 vs B2: B2 attention spread 16.1 ring-beams / 19% mass within +/-6 (global,
vertical stripes); B3 circular-CNN spread 2.8 / 100% within +/-6 (strict +/-6 diagonal
band) -> the circular conv is structurally incapable of an all-beam representation,
pinning GLOBAL all-beam mixing (not local structure-preservation) as load-bearing.

CPU-only (JAX_PLATFORMS=cpu). Imports build()/restore() from
`lidar_head_steering_probe.py` (keep both tools together). Use it to VERIFY a new
batch's beam-mixer (e.g. MLP-Mixer-over-beams, dilated circular CNN) is actually
global before attributing a result to globality.

Input:  --checkpoint label=<.../checkpoints/best>  (repeatable; >=1)
        --demo <demos.hdf5>  --output <out.json>  [--plot out.png]
        [--num-samples 200] [--rf 6] [--num-lidar 64] [--goal-dim 2] [--seed 0]
"""
import os, sys, argparse, json
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lidar_head_steering_probe import build, restore


def circdist(n):
    a = np.arange(n)
    d = np.abs(a[:, None] - a[None, :])
    return np.minimum(d, n - d).astype(np.float32)


def analyze(ckpt, demo, G, NB, ns, seed, rf):
    import h5py
    info = json.load(open(os.path.join(ckpt, "best_info.json")))
    obs_dim = int(info["obs_dim"])
    net, fe = build(info, G, NB)
    params = restore(ckpt, net, obs_dim)
    fe_params = {"params": params["params"]["feature_extractor"]}
    alo = info["goal_hidden_sizes"][-1] + info["lidar_hidden_size"]
    ahi = alo + NB

    rng = np.random.RandomState(seed)
    with h5py.File(demo, "r") as f:
        Ntot = f["observations"].shape[0]
        idx = np.sort(rng.choice(Ntot, min(ns, Ntot), replace=False))
        obs = f["observations"][idx].astype(np.float32)

    def profile_1(o):
        return fe.apply(fe_params, o[None])[0, alo:ahi]

    def vyaw_1(o):
        return net.apply(params, o[None])[0, 2]

    Jp = np.abs(np.asarray(jax.vmap(jax.jacrev(profile_1))(jnp.asarray(obs)))[:, :, G:G + NB])
    Jp_mean = Jp.mean(0)
    gy = np.abs(np.asarray(jax.vmap(jax.grad(vyaw_1))(jnp.asarray(obs)))[:, G:G + NB])
    gy_mean = gy.mean(0)

    CD = circdist(NB)
    rowmass = Jp_mean.sum(1) + 1e-12
    spread = float(((Jp_mean * CD).sum(1) / rowmass).mean())
    within = np.array([(np.minimum(np.abs(np.arange(NB) - i), NB - np.abs(np.arange(NB) - i)) <= rf)
                       for i in range(NB)])
    frac_local = float((Jp_mean * within).sum() / (Jp_mean.sum() + 1e-12))
    frac_diag = float((Jp_mean * (CD <= 1)).sum() / (Jp_mean.sum() + 1e-12))
    return dict(arch=info["architecture_type"], best_step=info.get("step"),
                profile_rf_spread_ringbeams=round(spread, 3),
                profile_frac_mass_within_rf=round(frac_local, 4), rf_beams=rf,
                profile_frac_mass_on_diag_band=round(frac_diag, 4),
                vyaw_lidar_grad_mean=round(float(gy_mean.mean()), 6),
                vyaw_lidar_grad_max=round(float(gy_mean.max()), 6)), Jp_mean


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="label=path/to/checkpoints/best ; repeatable")
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--num-samples", type=int, default=200)
    ap.add_argument("--rf", type=int, default=6, help="receptive-field half-width in beams")
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    G, NB = a.goal_dim, a.num_lidar

    pairs = []
    for spec in a.checkpoint:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            label, path = os.path.basename(os.path.dirname(os.path.dirname(spec))), spec
        pairs.append((label, path))

    res, mats = {}, {}
    for label, ck in pairs:
        r, Jp = analyze(ck, a.demo, G, NB, a.num_samples, a.seed, a.rf)
        res[label] = r
        mats[label] = Jp
        print(f"== {label} ({r['arch']}, step {r['best_step']}) ==")
        for k, v in r.items():
            if k not in ("arch", "best_step"):
                print(f"   {k:34s} {v}")

    json.dump(res, open(a.output, "w"), indent=2)
    print("wrote", a.output)

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(pairs)
        fig, ax = plt.subplots(1, n, figsize=(5 * n, 6), dpi=100, squeeze=False)
        for k, (label, _) in enumerate(pairs):
            im = ax[0][k].imshow(mats[label], cmap="viridis", aspect="equal")
            ax[0][k].set_title(f"{label}\nmean |d(profile_i)/d(lidar_j)|")
            ax[0][k].set_xlabel("source beam j"); ax[0][k].set_ylabel("output beam i")
            fig.colorbar(im, ax=ax[0][k], fraction=0.046)
        plt.tight_layout(); plt.savefig(a.plot); print("wrote", a.plot)


if __name__ == "__main__":
    main()
