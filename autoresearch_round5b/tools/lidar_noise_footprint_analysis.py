"""LIDAR obs-perturbation footprint analysis for a V5 six-density eval dir.

Purpose
-------
For any stream that injects an OBSERVATION perturbation on the LIDAR slice (additive
noise, dropout, quantization, masking) and wants to know WHY it helped one OOD density
band and hurt another: reconstruct the clean 64-beam LIDAR from the eval episode
GEOMETRY (the policy's saved obs/heading are NOT needed — beam-value distributions are
heading-invariant under full-360 sampling) and quantify the perturbation's footprint
relative to the geometric feature scales that separate adjacent density bands.

It answers the decisive question for a fixed-scalar obs-noise intervention:
  is sigma a "band-limited augmentation" (does noised-train-density resemble a denser
  clean band?) OR a "range-precision" perturbation (is sigma comparable to the
  inter-density mean-range step, i.e. does it erase the signal that distinguishes the
  bands?). On pure_rl-B1: sigma=0.05 (=0.5 m) left clutter UNCHANGED (band-limited
  refuted) and EQUALLED the d0.12->d0.16 mean-range step (0.543 m) -> it desensitizes
  the policy to the very signal that separates the OOD bands.

LIDAR model (faithful to src/navigation/utils/lidar_simulation.py default convention):
  num_beams beams uniform over 360 deg, ray-circle intersection vs active obstacles
  (circle radius --obs-radius) + room walls at +/- --wall, normalized value =
  range/max_range (0=close, 1=free). Obstacle padding sentinel: x <= --pad-thresh.

Input
-----
--eval-dir : one or more density-sweep dirs (each containing intensity_<d>/ subdirs
             with commands/trajectories/obstacle_positions/goal_positions .npy).
             Pass multiple (e.g. seed_1/density seed_2/density seed_3/density) to pool
             seeds. NB: this is the SAME schema as density_behavior_clearance_analysis.py.
--sigma : perturbation std in NORMALIZED LIDAR units (default 0.05; = sigma*max_range m).
--train-density : the density the policy trained on, as the intensity tag used for the
             noise-footprint comparison (default "0_04").
--output : JSON path for the per-density clean stats + footprint summary.

Output
------
JSON + printed tables: (A) clean per-density scan stats (mean beam, clutter<3m frac,
near<1m frac, median nearest-obstacle range); (B) the noise footprint — clutter index
of the noised train-density scans vs the clean spectrum; and the crux feature-scale
line: sigma-in-meters vs the inter-density mean-range step. CPU-only, seconds.

Applicable when
---------------
Explaining mechanistically why a fixed-level LIDAR observation perturbation moved a
density-sweep success curve (helped one band, hurt another) for ANY paradigm whose
eval writes the per-intensity .npy episode arrays. Schema dependency: the
intensity_<d>/ .npy arrays + a large-negative obstacle padding sentinel. The clean
LIDAR reconstruction (ray-circle + walls, heading-free statistics) is reusable for any
covariate-shift question read off geometry rather than the saved obs.
"""
import argparse, glob, json, os
import numpy as np


def episode_len(traj_ep):
    d = np.linalg.norm(np.diff(traj_ep, axis=0), axis=1)
    moving = d > 1e-4
    return int(np.max(np.where(moving)[0])) + 1 if moving.any() else 1


def make_scan_fn(num_beams, obs_radius, max_range, wall):
    angles = np.linspace(0, 2 * np.pi, num_beams, endpoint=False)
    raydir = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def scan(p, obs):
        rng = np.full(num_beams, max_range)
        if len(obs):
            oc = obs[None, :, :] - p[None, None, :]
            tca = np.einsum('bd,md->bm', raydir, oc[0])
            d2 = np.einsum('md,md->m', oc[0], oc[0])[None, :] - tca ** 2
            hit = (d2 <= obs_radius ** 2) & (tca > 0)
            thc = np.sqrt(np.clip(obs_radius ** 2 - d2, 0, None))
            t = np.where(hit, tca - thc, max_range)
            rng = np.minimum(rng, t.min(axis=1))
        if wall is not None:
            for ax in (0, 1):
                d = raydir[:, ax]
                with np.errstate(divide='ignore'):
                    for tt in ((wall - p[ax]) / d, (-wall - p[ax]) / d):
                        tt = np.where(tt > 0, tt, max_range)
                        rng = np.minimum(rng, tt)
        return np.minimum(rng, max_range) / max_range

    return scan


def sample_scans(eval_dirs, dtag, scan, pad_thresh, max_ts, success_only=True):
    scans = []
    for ed in eval_dirs:
        dd = os.path.join(ed, f"intensity_{dtag}")
        if not os.path.isdir(dd):
            continue
        traj = np.load(f"{dd}/trajectories.npy")
        obst = np.load(f"{dd}/obstacle_positions.npy")
        goal = np.load(f"{dd}/goal_positions.npy")
        n = traj.shape[0]
        per = max(1, max_ts // max(1, n) + 1)
        for i in range(n):
            T = episode_len(traj[i])
            pos = traj[i, :T + 1]
            if success_only and np.linalg.norm(pos[-1] - goal[i]) >= 0.6:
                continue
            ob = obst[i][obst[i, :, 0] > pad_thresh]
            step = max(1, T // per)
            for ti in range(0, T, step):
                scans.append(scan(pos[ti], ob))
                if len(scans) >= max_ts:
                    return np.array(scans)
    return np.array(scans) if scans else np.zeros((0, 1))


def stats(scans, max_range):
    return dict(
        mean_beam=float(scans.mean()),
        clutter_lt3m=float((scans < 0.3).mean()),
        near_lt1m=float((scans < 0.1).mean()),
        median_nearest_m=float(np.median(scans.min(axis=1)) * max_range),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", nargs="+", required=True,
                    help="one or more density-sweep dirs (intensity_<d>/ subdirs); "
                         "pass multiple seeds' dirs to pool")
    ap.add_argument("--output", required=True)
    ap.add_argument("--sigma", type=float, default=0.05,
                    help="perturbation std in normalized LIDAR units")
    ap.add_argument("--train-density", default="0_04",
                    help="intensity tag the policy trained on (for the footprint)")
    ap.add_argument("--densities", default="0_01,0_02,0_04,0_08,0_12,0_16")
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--obs-radius", type=float, default=0.3)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--wall", type=float, default=15.0,
                    help="room half-dimension for wall returns; pass <=0 to disable")
    ap.add_argument("--pad-thresh", type=float, default=-999.0)
    ap.add_argument("--max-ts-per-density", type=int, default=360)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    wall = args.wall if args.wall > 0 else None
    scan = make_scan_fn(args.num_beams, args.obs_radius, args.max_range, wall)
    dens = args.densities.split(",")

    clean = {}
    print("=== Probe A: clean per-density scan stats (success timesteps) ===")
    print(f"{'dens':>6} {'mean_beam':>9} {'clut<3m':>8} {'near<1m':>8} {'med_nearest_m':>13}")
    for dtag in dens:
        sc = sample_scans(args.eval_dir, dtag, scan, args.pad_thresh,
                          args.max_ts_per_density)
        if not len(sc):
            print(f"{dtag:>6}  (no episodes)")
            continue
        clean[dtag] = sc
        st = stats(sc, args.max_range)
        print(f"{dtag:>6} {st['mean_beam']:>9.4f} {st['clutter_lt3m']:>8.4f} "
              f"{st['near_lt1m']:>8.4f} {st['median_nearest_m']:>13.3f}")

    out = {"clean_stats": {d: stats(clean[d], args.max_range) for d in clean},
           "sigma_m": args.sigma * args.max_range}

    td = args.train_density
    if td in clean:
        print(f"\n=== Probe B: noise footprint (sigma={args.sigma} = "
              f"{args.sigma*args.max_range:.3f} m) on train density {td} ===")
        base = clean[td]
        noised = np.clip(base + rng.normal(0, args.sigma, base.shape), 0, 1)
        stn = stats(noised, args.max_range)
        print(f"clean   {td}: clutter<3m={(base<0.3).mean():.4f}")
        print(f"NOISED  {td}: clutter<3m={stn['clutter_lt3m']:.4f}  "
              f"(if ~unchanged -> noise does NOT manufacture clutter -> band-limited "
              f"augmentation refuted)")
        print("clean spectrum clutter<3m:")
        for dtag in dens:
            if dtag in clean:
                print(f"   {dtag}: {(clean[dtag]<0.3).mean():.4f}")
        out["noised_train_clutter_lt3m"] = stn["clutter_lt3m"]
        # crux: sigma_m vs adjacent inter-density mean-range step
        print("\n=== Crux: sigma vs inter-density mean-range step ===")
        present = [d for d in dens if d in clean]
        steps = {}
        for a, b in zip(present[:-1], present[1:]):
            step = (clean[a].mean() - clean[b].mean()) * args.max_range
            steps[f"{a}->{b}"] = step
            print(f"   mean-range step {a}->{b}: {step:.3f} m   (sigma={args.sigma*args.max_range:.3f} m)")
        out["inter_density_mean_range_step_m"] = steps

    json.dump(out, open(args.output, "w"), indent=2)
    print("\nwrote", args.output)


if __name__ == "__main__":
    main()
