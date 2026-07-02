#!/usr/bin/env python3
"""path_quality_decomposition.py — over- vs under-commitment decomposition.

For each navigation eval arm, computes path-quality instruments that let a
commitment-horizon (or any conversion-config) optimum be explained rather than
just observed. A genuine optimum shows BOTH flanking failure modes:

  OVER-commitment  -> low obstacle margins / high low-clearance-band intrusion
                      (commits to a far waypoint, cuts corners into clutter).
  UNDER-commitment -> poor goal-bearing tracking + circuitous paths
                      (fails to progress; the "variance" is path-level wander,
                      not necessarily high-frequency steering dither).

Per arm/density it reports: %steps with surface clearance < {0.2,0.4} m, median
margin, yaw-command sign-flip rate and RMS, median |goal-bearing error| (command
heading vs world bearing-to-goal), and path efficiency (path / straight-line) on
goal-reaching episodes. Active frames only (post-termination padding excluded).

Input  : --eval-dir holding per-config arm subdirs, each with
         density/intensity_<d>/{commands.npy,trajectories.npy,obstacle_positions.npy,goal_positions.npy}.
Output : --output JSON, per arm per density.

Usage:
  python path_quality_decomposition.py --eval-dir <root> \
      --arms static_lo1,static_lo3,static_lo5 --output pq.json \
      [--obstacle-radius 0.3 --robot-radius 0.3 --ctrl-dt 0.02]

Applicable when: comparing a family of nav policies / conversion configs to locate
and EXPLAIN a quality optimum (e.g. lookahead/commitment-horizon sweeps); recurs
wherever the dense-OOD tail trades goal-progress against obstacle-margin.
"""
import argparse, glob, json, os
import numpy as np


def clean_obs(obs):
    o = obs[np.isfinite(obs).all(1)]
    return o[np.linalg.norm(o, axis=1) < 1e3]


def densities(arm):
    return sorted(os.path.basename(p) for p in glob.glob(f"{arm}/density/intensity_*"))


def arm_density(arm_dir, dens, dcoll, dt):
    c = np.load(f"{arm_dir}/density/{dens}/commands.npy")
    t = np.load(f"{arm_dir}/density/{dens}/trajectories.npy")
    ob = np.load(f"{arm_dir}/density/{dens}/obstacle_positions.npy")
    goal = np.load(f"{arm_dir}/density/{dens}/goal_positions.npy")
    N = c.shape[0]
    intr02, intr04, marg, flipr, rmsd, gberr, peff = [], [], [], [], [], [], []
    for i in range(N):
        disp = np.linalg.norm(np.diff(t[i], axis=0), axis=1)
        act = np.where(disp > 0.003)[0]
        if len(act) < 5:
            continue
        lo, hi = act[0], act[-1] + 1
        o = clean_obs(ob[i])
        if len(o) == 0:
            continue
        tr = t[i][lo:hi + 1]
        surf = np.linalg.norm(tr[:, None, :] - o[None], axis=2).min(1) - dcoll
        intr02.append((surf < 0.2).mean()); intr04.append((surf < 0.4).mean()); marg.append(np.median(surf))
        yaw = c[i][lo:hi, 2]
        sig = np.sign(yaw[np.abs(yaw) > 0.02])
        flips = int(np.sum(np.diff(sig) != 0)) if len(sig) > 1 else 0
        dur = (hi - lo) * dt
        flipr.append(flips / max(dur, 1e-6)); rmsd.append(float(np.sqrt(np.mean(yaw ** 2))))
        mv = np.diff(tr, axis=0); hd = np.arctan2(mv[:, 1], mv[:, 0])
        bg = goal[i] - tr[:-1]; bgang = np.arctan2(bg[:, 1], bg[:, 0])
        err = np.abs(np.angle(np.exp(1j * (hd - bgang))))
        gberr.append(float(np.degrees(np.median(err))))
        dg = np.linalg.norm(t[i] - goal[i], axis=1); gh = np.where(dg < 0.5)[0]
        if len(gh):
            plen = float(np.sum(np.linalg.norm(np.diff(t[i][:gh[0] + 1], axis=0), axis=1)))
            sld = float(np.linalg.norm(goal[i] - t[i][0]))
            if sld > 1:
                peff.append(plen / sld)
    return {
        "pct_steps_clr_lt0p2m": float(100 * np.mean(intr02)) if intr02 else None,
        "pct_steps_clr_lt0p4m": float(100 * np.mean(intr04)) if intr04 else None,
        "median_margin_m": float(np.median(marg)) if marg else None,
        "yaw_signflip_per_s": float(np.mean(flipr)) if flipr else None,
        "yaw_rms": float(np.mean(rmsd)) if rmsd else None,
        "median_goal_bearing_err_deg": float(np.median(gberr)) if gberr else None,
        "path_efficiency_median": float(np.median(peff)) if peff else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="root holding per-config arm subdirs")
    ap.add_argument("--arms", required=True, help="comma-separated arm subdir names")
    ap.add_argument("--output", required=True)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    args = ap.parse_args()

    dcoll = args.obstacle_radius + args.robot_radius
    out = {"per_arm": {}}
    for arm in args.arms.split(","):
        arm = arm.strip()
        ad = os.path.join(args.eval_dir, arm)
        out["per_arm"][arm] = {}
        for dens in densities(ad):
            try:
                out["per_arm"][arm][dens] = arm_density(ad, dens, dcoll, args.ctrl_dt)
            except FileNotFoundError:
                continue
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
