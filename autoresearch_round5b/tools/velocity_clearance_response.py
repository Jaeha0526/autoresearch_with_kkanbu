#!/usr/bin/env python
"""velocity_clearance_response.py — read out whether a navigation policy BRAKES near obstacles.

For a V5 six-density eval dir (the `intensity_*/` `.npy` arrays), reconstructs planar speed from
consecutive trajectory positions (dt = ctrl_dt) and bins it by ground-truth SURFACE clearance to the
nearest obstacle. A policy that learned a velocity-coupled clearance/braking response shows speed
DECREASING monotonically as clearance shrinks toward contact; a "fast, no-brake" policy holds ~full
speed right into contact (and collides). This is the direct behavioral footprint of any braking /
caution / clearance-coupled reward lever (reward-route OR potential-based/PBRS).

Post-termination padding frames are dropped via steps_to_goal (successes) and the trajectory freeze
point, so the speed estimate reflects real motion only.

Output JSON: per density, mean planar speed per clearance bin + near-contact speed (clr < near_thresh)
+ sample counts. Print shows the speed-vs-clearance table (the braking signature).

Built for d06-B2 (found braking present in only 1/3 seeds); directly applicable to d10-family PBRS
clearance_braking levers.
"""
import argparse, json, os, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help=".../eval/seed_X/density (contains intensity_*/)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--dt", type=float, default=0.02, help="ctrl_dt seconds between trajectory samples")
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--pad-abs", type=float, default=100.0)
    ap.add_argument("--move-eps", type=float, default=1e-4)
    ap.add_argument("--near-thresh", type=float, default=0.1, help="surface clearance (m) defining near-contact")
    ap.add_argument("--bins", type=str, default="-0.1,0.0,0.1,0.2,0.3,0.5,1.0,3.0")
    ap.add_argument("--min-density", type=float, default=0.0,
                    help="skip densities below this (brake is inactive in the open low band)")
    a = ap.parse_args()
    BINS = [float(x) for x in a.bins.split(",")]
    r_sum = a.robot_radius + a.obstacle_radius

    def clr_of(pos, obs):
        real = obs[(np.abs(obs[:, 0]) < a.pad_abs) & (np.abs(obs[:, 1]) < a.pad_abs)]
        if real.shape[0] == 0:
            return np.full(pos.shape[0], np.inf)
        return np.linalg.norm(pos[:, None, :] - real[None, :, :], axis=2).min(axis=1) - r_sum

    dens = sorted(d for d in os.listdir(a.eval_dir) if d.startswith("intensity_"))
    out = {}
    lab = [f"[{BINS[i]:.1f},{BINS[i+1]:.1f})" for i in range(len(BINS) - 1)]
    print("density  " + "  ".join(f"{l:>11}" for l in lab) + f"   spd@clr<{a.near_thresh}")
    for d in dens:
        try:
            dv = float(d.replace("intensity_", "").replace("_", "."))
        except ValueError:
            dv = 0.0
        if dv < a.min_density:
            continue
        dpath = os.path.join(a.eval_dir, d)
        if not os.path.exists(f"{dpath}/trajectories.npy"):
            print(f"{d}  SKIP (no trajectories.npy)"); continue
        traj = np.load(f"{dpath}/trajectories.npy"); obs = np.load(f"{dpath}/obstacle_positions.npy")
        stg = np.load(f"{dpath}/steps_to_goal.npy")
        binspeed = [[] for _ in range(len(BINS) - 1)]; near = []
        for i in range(traj.shape[0]):
            mv = np.linalg.norm(np.diff(traj[i], axis=0), axis=1)
            nz = np.where(mv > a.move_eps)[0]
            term = int(nz[-1]) if len(nz) else 0
            if term < 2:
                continue
            pos = traj[i, :term + 1]
            vel = np.linalg.norm(np.diff(pos, axis=0), axis=1) / a.dt
            cl = clr_of(pos[:-1], obs[i])
            idx = np.digitize(cl, BINS) - 1
            for b in range(len(BINS) - 1):
                m = idx == b
                if m.any():
                    binspeed[b].extend(vel[m].tolist())
            nc = cl < a.near_thresh
            if nc.any():
                near.extend(vel[nc].tolist())
        means = [float(np.mean(x)) if x else None for x in binspeed]
        out[d] = dict(bin_edges=BINS, bin_mean_speed=means,
                      bin_counts=[len(x) for x in binspeed],
                      speed_near_contact=float(np.mean(near)) if near else None,
                      n_near_contact=len(near))
        cells = " ".join(f"{(v if v is not None else float('nan')):11.3f}" for v in means)
        sn = out[d]["speed_near_contact"]
        print(f"{d}  {cells}   {(sn if sn is not None else float('nan')):.3f} (n={len(near)})")
    json.dump(out, open(a.output, "w"), indent=2)
    print("saved", a.output)

if __name__ == "__main__":
    main()
