"""Collision-approach command probe for V5 navigation density-sweep evals.

Purpose
-------
The companion `density_behavior_clearance_analysis.py` reports HOW CLOSE a policy
gets to obstacles (closest-approach clearance, split success/collision). This tool
answers the next question: at the MOMENT OF FAILURE, what does the control law DO in
the final approach — does it brake, strafe, or turn away, or drive straight in at
cruise speed? It classifies each episode (success / collision / timeout) by detecting
the trajectory's termination step and the clearance there, then measures the
final-approach command profile and a braking ratio, pooled over the densities/seeds
you point it at. The fingerprint of a collision-GEOMETRY failure (no evasive
primitive in the control law) is: collision episodes with high final vx, dead lateral
vy, brake_ratio >= ~1.0 (no deceleration into impact).

Input
-----
--eval-dir : one or more paths (comma-separated, or pass the flag repeatedly). Each
             may be either a density dir containing `intensity_<d>/` subdirs (e.g.
             .../eval/seed_1/density) OR a parent containing `seed_*/density`. The
             tool globs `intensity_*` subdirs and reads each one's
             commands.npy / trajectories.npy / obstacle_positions.npy / steps_to_goal.npy.
--densities  : comma list of density tags to include (default 0.08,0.12,0.16 = the
               OOD/high-density cells where collisions dominate).
--coll-radius: clearance (m) below which an early-terminated episode is a collision
               (default 0.9; collision contact ~0.6 m + margin).
--window     : final-approach window in control steps (default 25).
--output     : JSON path for the per-class aggregate.
--plot       : optional PNG path for the collision-cohort approach-speed curve.

Output
------
JSON {classes: {success/collision/timeout: {n, vx_final, vy_final, vyaw_var_final,
vx_mid, brake_ratio}}, n_straight_in_collisions, ...} + printed table. CPU-only,
seconds. brake_ratio = (mean vx last 10 steps) / (mean vx 50-75 steps earlier);
~1.0 => no braking on approach, <1 => slows down.

Applicable when
---------------
Diagnosing the collision-geometry of ANY V5 navigation stream's high-density
failures (does the policy execute evasive maneuvers, or drive a fixed control law
into obstacles?). Schema dependency: the per-`intensity_*` `.npy` episode arrays
written by `main.py evaluate` (commands vx/vy/vyaw, trajectories, obstacle_positions,
steps_to_goal). Obstacle padding assumed non-finite; adjust if your run pads with a
sentinel value instead.
"""
import argparse, glob, json, os
import numpy as np


def term_step(tr):
    mv = np.abs(np.diff(tr, axis=0)).sum(1)
    moving = np.where(mv > 1e-4)[0]
    return int(moving[-1] + 1) if len(moving) else 0


def find_intensity_dirs(eval_dir, densities):
    dirs = []
    for tag in densities:
        t = tag.replace(".", "_")
        # direct: eval_dir/intensity_<t>
        cand = sorted(glob.glob(os.path.join(eval_dir, f"intensity_{t}")))
        # nested: eval_dir/seed_*/density/intensity_<t>
        cand += sorted(glob.glob(os.path.join(eval_dir, "seed_*", "density", f"intensity_{t}")))
        cand += sorted(glob.glob(os.path.join(eval_dir, "*", "intensity_{t}".format(t=t))))
        dirs += cand
    return sorted(set(dirs))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, action="append",
                    help="density dir or parent; repeat or comma-separate for multiple seeds")
    ap.add_argument("--densities", default="0.08,0.12,0.16")
    ap.add_argument("--coll-radius", type=float, default=0.9)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--output", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    eval_dirs = []
    for e in args.eval_dir:
        eval_dirs += [x for x in e.split(",") if x]
    densities = [d.strip() for d in args.densities.split(",") if d.strip()]
    W = args.window

    idirs = []
    for e in eval_dirs:
        idirs += find_intensity_dirs(e, densities)
    if not idirs:
        raise SystemExit(f"No intensity_* dirs found under {eval_dirs} for densities {densities}")

    agg = {c: {"n": 0, "vx_final": [], "vy_final": [], "vyaw_var_final": [],
               "brake_ratio": [], "vx_mid": []} for c in ["success", "collision", "timeout"]}
    coll_curves = []
    n_straight = 0

    for base in idirs:
        traj = np.load(f"{base}/trajectories.npy")
        cmds = np.load(f"{base}/commands.npy")
        obst = np.load(f"{base}/obstacle_positions.npy")
        steps = np.load(f"{base}/steps_to_goal.npy")
        for i in range(traj.shape[0]):
            reached = steps[i] < 3000
            ts = int(min(steps[i], term_step(traj[i])))
            ob = obst[i]; ob = ob[np.isfinite(ob).all(1)]
            pos = traj[i, min(ts, traj.shape[1] - 1)]
            clr = np.sqrt(((pos - ob) ** 2).sum(1)).min() if len(ob) else np.nan
            if reached:
                cls = "success"
            elif ts < 2950 and clr < args.coll_radius:
                cls = "collision"
            else:
                cls = "timeout"
            lo = max(0, ts - W)
            c = cmds[i, lo:ts]
            if len(c) < 5:
                continue
            mid = cmds[i, max(0, ts - 3 * W):max(1, ts - 2 * W)]
            vx_mid = mid[:, 0].mean() if len(mid) else c[:, 0].mean()
            a = agg[cls]
            a["n"] += 1
            a["vx_final"].append(c[:, 0].mean())
            a["vy_final"].append(np.abs(c[:, 1]).mean())
            a["vyaw_var_final"].append(c[:, 2].var())
            a["vx_mid"].append(vx_mid)
            a["brake_ratio"].append(c[-10:, 0].mean() / (vx_mid + 1e-6))
            if cls == "collision":
                if c[:, 2].var() < 0.02:
                    n_straight += 1
                seg = cmds[i, max(0, ts - 60):ts, 0]
                if len(seg) == 60:
                    coll_curves.append(seg)

    out = {"classes": {}, "n_straight_in_collisions": n_straight,
           "intensity_dirs": idirs, "densities": densities,
           "coll_radius": args.coll_radius, "window": W}
    hdr = f"{'class':>10} {'n':>5} {'vx_final':>9} {'vy_final':>9} {'vyaw_var':>9} {'vx_mid':>8} {'brake_ratio':>11}"
    print(hdr)
    for c in ["success", "collision", "timeout"]:
        a = agg[c]
        if a["n"] == 0:
            continue
        row = {k: float(np.mean(a[k])) for k in ["vx_final", "vy_final", "vyaw_var_final", "vx_mid", "brake_ratio"]}
        row["n"] = a["n"]
        out["classes"][c] = row
        print(f"{c:>10} {a['n']:5d} {row['vx_final']:9.3f} {row['vy_final']:9.5f} "
              f"{row['vyaw_var_final']:9.4f} {row['vx_mid']:8.3f} {row['brake_ratio']:11.3f}")
    print(f"\nstraight-in collisions (vyaw_var<0.02): {n_straight}/{agg['collision']['n']}")
    print("brake_ratio ~1.0 => NO braking into impact; <1 => slows down.")

    if args.plot and coll_curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cc = np.array(coll_curves)
        x = np.arange(-60, 0)
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        ax.plot(x, cc.mean(0), "r-", lw=2, label=f"mean vx, n={len(cc)} collisions")
        ax.fill_between(x, np.percentile(cc, 25, 0), np.percentile(cc, 75, 0), alpha=0.25, color="r", label="IQR")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("control steps before collision (impact at 0)")
        ax.set_ylabel("commanded forward speed vx (m/s)")
        ax.set_title("collision approach: forward speed into the obstacle")
        ax.legend(); fig.tight_layout(); fig.savefig(args.plot)
        print(f"saved plot -> {args.plot}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
