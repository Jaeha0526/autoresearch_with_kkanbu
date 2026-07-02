#!/usr/bin/env python3
"""collision_commitment_probe.py — committed-vs-recoverable geometry for nav eval.

Reconstructs collisions from saved trajectory + obstacle geometry (no LIDAR needed)
and asks, for each collision, whether it was geometrically COMMITTED or RECOVERABLE
at the moment of interest: clearance, closing speed, and time-to-contact (TTC) vs a
recovery budget. Optionally anchors the "moment of interest" to the first frame an
A/B knob *fires* (command divergence vs a compare arm), to test whether a reactive
knob even gets a chance to act before the hit.

collision  : robot-center to nearest obstacle-center distance < (--obstacle-radius
             + --robot-radius).
TTC        : frontal-cone (±--cone-deg of motion heading) surface clearance divided
             by closing speed toward the nearest frontal obstacle.

Input  : --eval-dir = a single arm's dir with density/intensity_<d>/{trajectories.npy,
         obstacle_positions.npy, goal_positions.npy} (and commands.npy if --compare-arm).
Output : --output JSON, per density: collision count, and at the moment-of-interest
         the clearance / time-gap-to-collision / TTC distributions.

Usage:
  python collision_commitment_probe.py --eval-dir <root>/<arm> --output cc.json \
      [--density intensity_0_16] [--obstacle-radius 0.3] [--robot-radius 0.3] \
      [--ctrl-dt 0.02] [--cone-deg 30] [--compare-arm <root>/static_lo5 --window-s 2.0]

Applicable when: a collision-dominated nav eval where you must separate
"failure was geometrically committed early" from "recoverable but the policy/knob
failed to act" — recurs at dense OOD bands across streams (d07/d10/d11/pil_traj).
"""
import argparse, glob, json, os
import numpy as np


def clean_obs(obs):
    o = obs[np.isfinite(obs).all(1)]
    return o[np.linalg.norm(o, axis=1) < 1e3]


def densities(arm):
    return sorted(os.path.basename(p) for p in glob.glob(f"{arm}/density/intensity_*"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="single arm's eval dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--density", default=None, help="restrict to one intensity_<d> (default: all)")
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--cone-deg", type=float, default=30.0)
    ap.add_argument("--goal-tol", type=float, default=0.5)
    ap.add_argument("--compare-arm", default=None, help="dir of a baseline arm; moment-of-interest = first command divergence in the pre-collision window")
    ap.add_argument("--window-s", type=float, default=2.0)
    args = ap.parse_args()

    dcoll = args.obstacle_radius + args.robot_radius
    dt = args.ctrl_dt
    win = int(args.window_s / dt)
    dens_list = [args.density] if args.density else densities(args.eval_dir)
    out = {"eval_dir": args.eval_dir, "d_coll_center": dcoll, "per_density": {}}

    for dens in dens_list:
        base = f"{args.eval_dir}/density/{dens}"
        try:
            traj = np.load(f"{base}/trajectories.npy")
            obs = np.load(f"{base}/obstacle_positions.npy")
            goal = np.load(f"{base}/goal_positions.npy")
        except FileNotFoundError:
            continue
        cmp_fire = None
        if args.compare_arm:
            ca = np.load(f"{args.eval_dir}/density/{dens}/commands.npy")
            cb = np.load(f"{args.compare_arm}/density/{dens}/commands.npy")
            n = min(ca.shape[1], cb.shape[1]); e = min(ca.shape[0], cb.shape[0])
            cmp_fire = np.abs(ca[:e, :n] - cb[:e, :n]).max(-1) > 1e-6
        N, T = traj.shape[0], traj.shape[1] - 1
        collided, clr, gap, ttc, spd = [], [], [], [], []
        for i in range(N):
            o = clean_obs(obs[i])
            if len(o) == 0:
                continue
            md = np.linalg.norm(traj[i][:, None, :] - o[None], axis=2).min(1)
            hit = np.where(md[:T] < dcoll)[0]
            dg = np.linalg.norm(traj[i] - goal[i], axis=1); gh = np.where(dg < args.goal_tol)[0]
            if not (len(hit) and (len(gh) == 0 or hit[0] < gh[0])):
                continue
            tc = hit[0]; collided.append(i)
            # moment of interest
            if cmp_fire is not None:
                fr = np.where(cmp_fire[i, max(0, tc - win):tc])[0]
                if len(fr) == 0:
                    continue
                tm = max(0, tc - win) + fr[0]
            else:
                tm = max(0, tc - win)
            a = max(0, tm - 2); b = min(tm + 2, len(traj[i]) - 1)
            v = (traj[i][b] - traj[i][a]) / max((b - a) * dt, 1e-6)
            h = v / max(np.linalg.norm(v), 1e-6)
            rel = o - traj[i][tm]; rng = np.linalg.norm(rel, axis=1)
            ang = np.abs(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) - np.degrees(np.arctan2(h[1], h[0])))
            ang = np.minimum(ang, 360 - ang); front = ang <= args.cone_deg
            if front.sum() == 0:
                continue
            ci = np.argmin(rng[front]); c = max(rng[front][ci] - dcoll, 0.0)
            dobs = o[front][ci] - traj[i][tm]; dobs = dobs / max(np.linalg.norm(dobs), 1e-6)
            closing = float(np.dot(v, dobs))
            clr.append(c); gap.append((tc - tm) * dt); spd.append(float(np.linalg.norm(v)))
            if closing > 0.1:
                ttc.append(c / closing)
        rec = {"n_episodes": N, "n_collided": len(collided),
               "n_moment_resolved": len(clr)}
        if clr:
            rec.update({
                "clearance_m_p50": float(np.median(clr)),
                "clearance_m_p25": float(np.percentile(clr, 25)),
                "time_gap_s_p50": float(np.median(gap)),
                "robot_speed_p50": float(np.median(spd)),
                "frac_comfortable_clearance_gt0p5": float(np.mean(np.array(clr) > 0.5)),
            })
        if ttc:
            t = np.array(ttc)
            rec.update({"ttc_s_p50": float(np.median(t)),
                        "frac_ttc_lt0p5s": float((t < 0.5).mean()),
                        "frac_ttc_lt0p3s": float((t < 0.3).mean())})
        out["per_density"][dens] = rec
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
