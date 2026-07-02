"""Braking-onset / reaction-horizon geometry probe for V5 navigation density evals.

Purpose
-------
Complements `collision_approach_command_probe.py` (which measures the final-approach
COMMAND profile). This tool measures the approach GEOMETRY that distinguishes a
REACTIVE (in-range, fixed-horizon) caution mechanism from an ANTICIPATORY one. For
each episode it detects termination (success / collision / timeout) and, split by
cohort and density, reports:

  - braking-ONSET clearance: the nearest-obstacle clearance at the step where the
    forward command vx first drops below `--brake-thresh` (default -0.05) inside the
    final `--window` steps. A reactive d_safe-gated brake shows a flat, density-
    -INVARIANT collision-cohort onset (~the gate radius); an anticipatory mechanism
    brakes at larger, density-scaling clearance.
  - clearance at termination (collisions ~= contact radius confirms genuine impact).
  - crowd@R: # real obstacles within R metres of the robot at termination.
  - max angular escape gap (deg) among obstacles within `--gap-radius` (360 = open;
    small => boxed-in).
  - obstacle nearest-neighbour spacing (median, within `--spacing-radius`).
  - collision rate and the fraction of collision episodes in which the brake fires
    at all (a falling fraction => the mechanism is increasingly absent at impact).

The diagnostic signature of a TOO-LATE reactive brake (vs an anticipatory one):
collision-cohort onset clearance is FLAT across density (pinned at the gate) while
collision rate climbs and the success cohort brakes at a strictly larger clearance.

Input
-----
--eval-dir : one or more paths (comma-separated or repeat the flag). Each may be a
             `.../seed_S/density` dir (contains `intensity_<d>/`) or a parent of
             `seed_*/density`. Globs `intensity_<d>/{trajectories,commands,
             obstacle_positions}.npy`.
--densities: comma list of density tags (default 0.04,0.08,0.12,0.16).
--coll-radius : clearance (m) below which an early-terminated episode is a collision
                (default 0.9; contact ~0.6 + margin).
--window / --brake-thresh / --gap-radius / --spacing-radius : see above.
--sentinel : |coord| above which an obstacle slot is treated as padding (default
             500; the V5 evaluator pads with (1000,1000)).
--output / --plot : optional JSON / PNG paths.

Output
------
Printed per-density x per-cohort table + JSON. The cohort-split braking-onset trace
is the load-bearing read; pooled means mix cohorts and understate the effect.
CPU-only, seconds.

Applicable when
---------------
Diagnosing WHY a caution/braking reward or perception change helps at moderate
density but not the densest cell — i.e. separating "the brake is absent/too weak"
from "the brake is structurally TOO LATE (fixed reactive horizon outrun by the
field)". Works for any V5 stream whose eval writes the per-`intensity_*` `.npy`
episode arrays (`main.py evaluate`). Schema: commands (vx,vy,vyaw), trajectories,
obstacle_positions (finite sentinel padding).
"""
import argparse, glob, json, os
import numpy as np

try:
    from scipy.spatial import cKDTree
    _HAVE_KD = True
except Exception:
    _HAVE_KD = False


def term_step(tr):
    mv = np.abs(np.diff(tr, axis=0)).sum(1)
    moving = np.where(mv > 1e-4)[0]
    return int(moving[-1] + 1) if len(moving) else 0


def find_intensity_dirs(eval_dir, densities):
    dirs = []
    for tag in densities:
        t = tag.replace(".", "_")
        dirs += sorted(glob.glob(os.path.join(eval_dir, f"intensity_{t}")))
        dirs += sorted(glob.glob(os.path.join(eval_dir, "seed_*", "density", f"intensity_{t}")))
    return sorted(set(dirs))


def max_angular_gap(rel):
    if len(rel) == 0:
        return 360.0
    ang = np.sort(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360.0)
    if len(ang) == 1:
        return 360.0
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    return float(gaps.max())


def nn_spacing(obs, center, within):
    d = np.linalg.norm(obs - center, axis=1)
    loc = obs[d < within]
    if len(loc) < 2:
        return np.nan
    if _HAVE_KD:
        t = cKDTree(loc)
        dd, _ = t.query(loc, k=2)
        return float(np.median(dd[:, 1]))
    # O(n^2) fallback
    D = np.linalg.norm(loc[:, None, :] - loc[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))


def onset_clearance(tr, cmd, obs, ts, window, thresh):
    lo = max(1, ts - window)
    vx = cmd[lo:ts, 0]
    if len(vx) == 0 or len(obs) == 0:
        return np.nan
    br = vx < thresh
    if not br.any():
        return np.nan
    onset = lo + int(np.argmax(br))
    return float(np.linalg.norm(obs - tr[onset], axis=1).min())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, action="append")
    ap.add_argument("--densities", default="0.04,0.08,0.12,0.16")
    ap.add_argument("--coll-radius", type=float, default=0.9)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--brake-thresh", type=float, default=-0.05)
    ap.add_argument("--gap-radius", type=float, default=3.0)
    ap.add_argument("--spacing-radius", type=float, default=6.0)
    ap.add_argument("--sentinel", type=float, default=500.0)
    ap.add_argument("--output", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    eval_dirs = []
    for e in args.eval_dir:
        eval_dirs += [x for x in e.split(",") if x]
    densities = [d.strip() for d in args.densities.split(",") if d.strip()]

    out = {}
    for dens in densities:
        idirs = []
        for e in eval_dirs:
            idirs += find_intensity_dirs(e, [dens])
        idirs = sorted(set(idirs))
        rows = {"success": [], "collision": [], "timeout": []}
        coll_brake_fires = 0
        for D in idirs:
            try:
                TR = np.load(os.path.join(D, "trajectories.npy"))
                CM = np.load(os.path.join(D, "commands.npy"))
                OB = np.load(os.path.join(D, "obstacle_positions.npy"))
            except FileNotFoundError:
                continue
            for i in range(TR.shape[0]):
                tr, cmd = TR[i], CM[i]
                obs = OB[i][(np.abs(OB[i]) < args.sentinel).all(1)]
                ts = term_step(tr)
                if ts < 2:
                    continue
                pos = tr[ts]
                clr = float(np.linalg.norm(obs - pos, axis=1).min()) if len(obs) else np.nan
                if ts >= 2999:
                    cls = "timeout"
                elif clr < args.coll_radius:
                    cls = "collision"
                else:
                    cls = "success"
                d = np.linalg.norm(obs - pos, axis=1) if len(obs) else np.array([np.inf])
                onset = onset_clearance(tr, cmd, obs, ts, args.window, args.brake_thresh)
                rows[cls].append((
                    clr,
                    int((d < 2.0).sum()), int((d < args.gap_radius).sum()),
                    max_angular_gap(obs[d < args.gap_radius] - pos) if len(obs) else 360.0,
                    onset,
                    nn_spacing(obs, pos, args.spacing_radius) if len(obs) else np.nan,
                ))
                if cls == "collision" and np.isfinite(onset):
                    coll_brake_fires += 1
        ncoll = len(rows["collision"])
        ntot = sum(len(v) for v in rows.values())
        out[dens] = {"coll_rate": 100.0 * ncoll / max(ntot, 1),
                     "brake_fires_in_coll_pct": 100.0 * coll_brake_fires / max(ncoll, 1),
                     "n_total": ntot, "cohorts": {}}
        print(f"\n############### DENSITY {dens}  (coll {out[dens]['coll_rate']:.1f}%, "
              f"brake-fires-in-coll {out[dens]['brake_fires_in_coll_pct']:.1f}%) ###############")
        print(f"{'class':>10} {'n':>4} {'clr':>6} {'crowd<2':>8} {'crowd<R':>8} "
              f"{'gap_deg':>8} {'onset_clr':>9} {'spacing':>8}")
        for cls in ("success", "collision", "timeout"):
            a = np.array(rows[cls], dtype=float)
            if len(a) == 0:
                continue
            rec = dict(n=len(a), clr=float(np.nanmean(a[:, 0])),
                       crowd2=float(np.nanmean(a[:, 1])), crowdR=float(np.nanmean(a[:, 2])),
                       gap_deg=float(np.nanmedian(a[:, 3])),
                       onset_clr=float(np.nanmean(a[:, 4])),
                       spacing=float(np.nanmedian(a[:, 5])))
            out[dens]["cohorts"][cls] = rec
            print(f"{cls:>10} {rec['n']:>4} {rec['clr']:>6.2f} {rec['crowd2']:>8.2f} "
                  f"{rec['crowdR']:>8.2f} {rec['gap_deg']:>8.1f} {rec['onset_clr']:>9.2f} "
                  f"{rec['spacing']:>8.2f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [float(d) for d in densities]
        def series(cls, key):
            return [out[d]["cohorts"].get(cls, {}).get(key, np.nan) for d in densities]
        fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=100)
        ax[0].plot(xs, series("success", "onset_clr"), "o-", color="C2", label="success onset")
        ax[0].plot(xs, series("collision", "onset_clr"), "s-", color="C3", label="collision onset")
        ax[0].plot(xs, series("collision", "clr"), "^--", color="0.4", label="impact clearance")
        ax[0].set_xlabel("density"); ax[0].set_ylabel("clearance (m)")
        ax[0].set_title("Braking-onset horizon by cohort"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        ax[1].plot(xs, [out[d]["coll_rate"] for d in densities], "o-", color="C1", label="collision %")
        ax[1].plot(xs, [out[d]["brake_fires_in_coll_pct"] for d in densities], "s-", color="C0",
                   label="brake-fires-in-coll %")
        ax[1].set_xlabel("density"); ax[1].set_ylabel("percent")
        ax[1].set_title("Collisions vs brake engagement"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(args.plot); print("\nwrote", args.plot)

    if args.output:
        json.dump(out, open(args.output, "w"), indent=1)
        print("wrote", args.output)


if __name__ == "__main__":
    main()
