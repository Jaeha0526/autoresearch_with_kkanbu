#!/usr/bin/env python3
"""bc_reweight_effectiveness_probe.py

Data-side diagnostic for a near-obstacle / proximity-conditioned BC LOSS-REWEIGHTING
lever (e.g. d07-B2's `w_i = 1 + beta * p_i^gamma`, `p_i = 1 - clip(min(lidar),0,1)`,
mean-normalized per minibatch). Answers two questions WITHOUT any training or rollout:

  (1) DID THE LEVER BITE? — over the actual demo distribution, how much does the
      mean-normalized weight differentiate frames, and what fraction of the effective
      gradient mass is actually shifted onto the truly-near-obstacle frames? In a dense
      forest nearly every frame is "near," so a closeness weight can over-represent the
      near frames by only a tiny factor (d07-B2: 1.2x at min-beam<0.15) -> the lever is
      too weak to matter.

  (2) IS THERE ANYTHING TO RECOVER? — the EXPERT action repertoire (vx / |vy| / |vyaw|)
      binned by nearest-obstacle proximity. If the expert never brakes (flat vx), never
      strafes (vy==0), and only mildly increases a capped yaw near obstacles, then
      up-fitting near-obstacle frames just re-fits the same non-evasive repertoire -> the
      reweighting cannot synthesize an evasion primitive the demonstrations lack.

The combination (weak lever + non-evasive yaw-only expert target) is the fingerprint of
a fixed-dataset loss-reweighting that cannot break an OOD collision ceiling.

INPUT:  a navigation imitation HDF5 with `observations` (N, obs_dim) and `actions`
        (N, 3 = [vx, vy, vyaw]); LIDAR beams at obs[lidar_slice].
OUTPUT: a JSON report (also printed).

SCHEMA: assumes the forest BC HDF5 layout (observations/actions datasets). Action order
        [vx, vy, vyaw] is the PIL-Control / velocity-BC convention.

Example:
  python bc_reweight_effectiveness_probe.py \
      --hdf5 data/imitation/forest/h1_clean.hdf5 \
      --beta 3.0 --gamma 2.0 --lidar-start 2 --lidar-dim 64 \
      --num-samples 200000 --output reweight.json
"""
import argparse, json
import numpy as np
import h5py


def pct(x, qs):
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in qs}


def band(mask, vx, vy, vyaw, name):
    return dict(name=name, n=int(mask.sum()),
                vx_mean=round(float(vx[mask].mean()), 4),
                vy_abs_mean=round(float(vy[mask].mean()), 4),
                vyaw_abs_mean=round(float(vyaw[mask].mean()), 4),
                vyaw_p95=round(float(np.percentile(vyaw[mask], 95)), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", "--demo", dest="hdf5", required=True,
                    help="imitation HDF5 with observations + actions")
    ap.add_argument("--output", required=True)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--lidar-start", type=int, default=2)
    ap.add_argument("--lidar-dim", type=int, default=64)
    ap.add_argument("--num-samples", type=int, default=200000)
    ap.add_argument("--near-thresholds", default="0.15,0.2,0.25",
                    help="min-beam cutoffs (m) defining 'near-obstacle' frames")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    f = h5py.File(args.hdf5, "r")
    obs, act = f["observations"], f["actions"]
    N = obs.shape[0]
    rng = np.random.default_rng(args.seed)
    n = min(args.num_samples, N)
    idx = np.sort(rng.choice(N, n, replace=False))
    O = obs[idx, :]
    A = act[idx, :]
    ls, ld = args.lidar_start, args.lidar_dim
    lidar = O[:, ls:ls + ld]
    minbeam = lidar.min(axis=1)
    p = 1.0 - np.clip(minbeam, 0, 1)
    w_raw = 1.0 + args.beta * (p ** args.gamma)
    w = w_raw / w_raw.mean()  # global-mean-normalize (proxy for per-minibatch mean=1)

    res = {"hdf5": args.hdf5, "n": int(n), "beta": args.beta, "gamma": args.gamma}
    res["minbeam"] = dict(min=round(float(minbeam.min()), 4),
                          max=round(float(minbeam.max()), 4),
                          mean=round(float(minbeam.mean()), 4),
                          **pct(minbeam, [1, 5, 25, 50, 75, 95, 99]))
    res["p_closeness"] = dict(mean=round(float(p.mean()), 4),
                              **pct(p, [1, 5, 25, 50, 75, 95, 99]))
    res["frac_p_gt_0.5"] = round(float((p > 0.5).mean()), 4)
    res["w_normalized"] = dict(min=round(float(w.min()), 4), max=round(float(w.max()), 4),
                               std=round(float(w.std()), 4),
                               **pct(w, [1, 5, 25, 50, 75, 95, 99]))
    res["w_spread_p99_over_p1"] = round(float(np.percentile(w, 99) /
                                               max(np.percentile(w, 1), 1e-9)), 3)
    # how much gradient mass actually moves onto near frames
    res["lever_bite"] = {}
    for thr in [float(t) for t in args.near_thresholds.split(",")]:
        near = minbeam < thr
        ff = float(near.mean())
        fw = float(w[near].sum() / w.sum())
        res["lever_bite"][f"near_lt_{thr}"] = dict(
            frac_frames=round(ff, 4), frac_weight=round(fw, 4),
            weight_overrepresentation=round(fw / max(ff, 1e-9), 3))

    vx = A[:, 0]
    vy = np.abs(A[:, 1])
    vyaw = np.abs(A[:, 2])
    res["expert_repertoire_by_proximity"] = [
        band(minbeam < 0.15, vx, vy, vyaw, "near<0.15"),
        band((minbeam >= 0.15) & (minbeam < 0.3), vx, vy, vyaw, "mid0.15-0.3"),
        band(minbeam >= 0.3, vx, vy, vyaw, "far>=0.3"),
    ]
    res["expert_global"] = dict(
        vx_mean=round(float(vx.mean()), 4),
        vy_abs_mean=round(float(vy.mean()), 4),
        vy_abs_p99=round(float(np.percentile(vy, 99)), 4),
        vyaw_abs_mean=round(float(vyaw.mean()), 4),
        vyaw_abs_p99=round(float(np.percentile(vyaw, 99)), 4),
        frac_vy_gt_0_1=round(float((vy > 0.1).mean()), 4))
    # convenience verdict fields
    near015 = res["expert_repertoire_by_proximity"][0]
    far = res["expert_repertoire_by_proximity"][2]
    res["verdict"] = dict(
        yaw_near_over_far=round(near015["vyaw_abs_mean"] / max(far["vyaw_abs_mean"], 1e-9), 3),
        vx_near_over_far=round(near015["vx_mean"] / max(far["vx_mean"], 1e-9), 3),
        expert_strafes=bool(res["expert_global"]["frac_vy_gt_0_1"] > 0.001))

    json.dump(res, open(args.output, "w"), indent=2)
    print(json.dumps(res, indent=2))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
