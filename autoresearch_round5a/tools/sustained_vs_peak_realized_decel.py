#!/usr/bin/env python3
"""sustained_vs_peak_realized_decel.py

Distinguish a GENUINE physical brake ceiling (the frozen-loco layer delivers ~0
SUSTAINED deceleration near contact) from the optimistic point-mass "brake-feasible"
verdict that `collision_avoidance_feasibility.py` computes off PEAK single-step decel.

For a collision-dominated navigation density-sweep eval bundle (V5 main.py-evaluate
layout: trajectories.npy + obstacle_positions.npy per intensity dir), this reconstructs
each contact collision purely from robot/obstacle geometry (no LIDAR/obs needed) and
reports, over the final `--window-s` seconds before contact:
  - SUSTAINED (median) realized deceleration = -d(speed)/dt medianed over the approach
    window (a genuine brake ceiling shows this ~0 or even negative = still accelerating in);
  - PEAK realized deceleration (max over the window) = the transient single-step spike that
    a point-mass feasibility surrogate optimistically assumes can be held;
  - speed-at-contact distribution;
  - the fraction of collision-approaches with effectively NO braking (sustained < --no-brake-thresh);
  - implied stopping distance from a reference speed at the sustained vs an assumed decel.

The load-bearing read: if PEAK decel is several m/s^2 (so a point-mass tool says
"brake-feasible / unexploited lever") but SUSTAINED decel is ~0 and speed-at-contact is
~cruise, the failure is a frozen-loco brake CEILING, not a policy speed-control lever left
on the table. First used on privileged_rl-B2 (δ0.16): sustained median -0.21 m/s^2, 90%
no-braking, speed@contact 1.40 m/s, while a peak-decel feasibility tool called it feasible.

Input:  one or more intensity dirs (e.g. .../seed_N/.../density/intensity_0_16), each with
        trajectories.npy (E,T+1,2) and obstacle_positions.npy (E,Nobs,2).
Output: JSON with per-dir and aggregate sustained/peak/speed-at-contact stats.

Usage:
  python sustained_vs_peak_realized_decel.py \
    --eval-dirs '.../seed_1/.../intensity_0_16,.../seed_2/.../intensity_0_16' \
    --output decel.json [--window-s 0.5] [--ctrl-dt 0.02] [--robot-radius 0.3]
    [--obstacle-radius 0.3] [--ref-speed 1.26] [--assumed-decel 1.64] [--no-brake-thresh 0.3]
"""
import argparse, json, os
import numpy as np


def _surface_clearance(traj, obst, r_contact):
    """Per-timestep min surface clearance to any (finite) obstacle center."""
    ob = obst[np.isfinite(obst).all(axis=1)]
    if ob.shape[0] == 0:
        return None
    d = np.linalg.norm(traj[:, None, :] - ob[None, :, :], axis=2)  # (T+1, Nobs)
    return d.min(axis=1) - r_contact


def analyze_dir(d, ctrl_dt, r_contact, window_s, contact_eps, no_brake_thresh):
    traj = np.load(os.path.join(d, "trajectories.npy"))
    obst = np.load(os.path.join(d, "obstacle_positions.npy"))
    win = max(2, int(round(window_s / ctrl_dt)))
    sust, peak, spd_c = [], [], []
    for e in range(traj.shape[0]):
        p = traj[e]
        vel = np.diff(p, axis=0) / ctrl_dt
        spd = np.linalg.norm(vel, axis=1)
        clr = _surface_clearance(p, obst[e], r_contact)
        if clr is None:
            continue
        ci = np.where(clr[: len(spd)] < contact_eps)[0]
        if len(ci) == 0 or ci[0] < 10:
            continue
        c = ci[0]
        seg = spd[max(0, c - win):c]
        if len(seg) < 3:
            continue
        dec = -np.diff(seg) / ctrl_dt
        sust.append(float(np.median(dec)))
        peak.append(float(np.max(dec)))
        spd_c.append(float(spd[c - 1]))
    return np.array(sust), np.array(peak), np.array(spd_c)


def _stats(a):
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "median": float(np.median(a)), "mean": float(np.mean(a)),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", required=True, help="comma-separated intensity dirs (one per seed)")
    # accepted for tool-index CLI-arg convention (single dir alias)
    ap.add_argument("--eval-dir", default=None, help="alias: single intensity dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--contact-eps", type=float, default=0.02)
    ap.add_argument("--ref-speed", type=float, default=1.26, help="reference speed for stop-distance calc")
    ap.add_argument("--assumed-decel", type=float, default=1.64, help="external/sibling sustained decel figure")
    ap.add_argument("--no-brake-thresh", type=float, default=0.3, help="sustained decel below this = no real braking")
    a = ap.parse_args()

    dirs = [a.eval_dir] if a.eval_dir else [x for x in a.eval_dirs.split(",") if x]
    r_contact = a.robot_radius + a.obstacle_radius
    all_s, all_p, all_c = [], [], []
    per_dir = {}
    for d in dirs:
        s, p, c = analyze_dir(d, a.ctrl_dt, r_contact, a.window_s, a.contact_eps, a.no_brake_thresh)
        per_dir[d] = {"sustained": _stats(s), "peak": _stats(p), "speed_at_contact": _stats(c)}
        all_s += list(s); all_p += list(p); all_c += list(c)
    all_s, all_p, all_c = np.array(all_s), np.array(all_p), np.array(all_c)

    out = {"params": vars(a), "n_collisions": int(len(all_s)),
           "sustained_decel": _stats(all_s), "peak_decel": _stats(all_p),
           "speed_at_contact": _stats(all_c), "per_dir": per_dir}
    if len(all_s):
        out["frac_no_braking"] = float((all_s < a.no_brake_thresh).mean())
        med_s = float(np.median(all_s))
        out["stop_distance_m"] = {
            "at_sustained_median": (a.ref_speed ** 2 / (2 * med_s)) if med_s > 0 else None,
            "at_assumed_decel": a.ref_speed ** 2 / (2 * a.assumed_decel),
        }
        out["verdict"] = ("SUSTAINED_BRAKE_CEILING" if med_s < a.no_brake_thresh
                          and float(np.median(all_p)) > 1.0 else "SUSTAINED_BRAKING_PRESENT")
    with open(a.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"n_collisions={out['n_collisions']}  sustained_median={out['sustained_decel'].get('median')}  "
          f"peak_median={out['peak_decel'].get('median')}  speed@contact_median={out['speed_at_contact'].get('median')}  "
          f"verdict={out.get('verdict')}")
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
