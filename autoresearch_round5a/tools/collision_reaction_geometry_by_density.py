#!/usr/bin/env python3
"""collision_reaction_geometry_by_density.py

Density-agnostic diagnostic of HOW a navigation policy collides, from a standard
V5 evaluator density-sweep bundle. Two reusable primitives:

  (1) Geometric outcome reclassification (robust to non-terminal-collision envs):
      a collided episode's trajectory FREEZES at the impact point with terminal
      clearance < --contact-dist; success = steps_to_goal < episode_length;
      everything else (frozen near horizon / large terminal clearance) = timeout.

  (2) Pre-impact heading-commitment + collision geometry, per density:
        - mean |vyaw| and vyaw-std in the --window steps before impact
          (low std = committed/smooth heading, NOT oscillation/jitter),
        - mean vx into impact (does the policy slow down?),
        - reaction window = steps the HIT obstacle stayed within --react-radius
          before impact (LONG = the obstacle was detectable in time; the failure
          is steering, not detection latency),
        - clearance-dropoff rate (m/step) over that final approach,
        - "straight-in" fraction = collisions with pre-impact vyaw-std < 0.10
          (drove in with no evasive turn).

Distinguishes an oscillation/decision-jitter (memoryless) failure (high vyaw
activity) from a committed-heading reactivity failure (straight-in, full speed,
long reaction window). First used on pil_trajectory-B1 (action-history k=0->1
falsification: collisions were committed full-speed straight-ins with ~80-105
step reaction windows -> reactivity, not memory).

INPUT  : --eval-dir = a density-sweep dir containing intensity_<d>/ subdirs, each
         with trajectories.npy (N,T+1,2), commands.npy (N,T,3 = vx,vy,vyaw),
         obstacle_positions.npy (N,M,2), goal_positions.npy (N,2),
         steps_to_goal.npy (N,).
OUTPUT : --output = JSON with per-density outcome counts + collision-geometry stats.

CPU-only numpy. Seconds for a 6-density x 100-episode sweep.
"""
import argparse, json, os, re, glob
import numpy as np


def freeze_step(p):
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    mv = np.where(d > 1e-5)[0]
    return (mv.max() + 1) if len(mv) else 0


def find_densities(eval_dir):
    out = []
    for d in sorted(glob.glob(os.path.join(eval_dir, "intensity_*"))):
        m = re.search(r"intensity_(\d+)_(\d+)", os.path.basename(d))
        if m:
            out.append((float(f"{m.group(1)}.{m.group(2)}"), d))
    return out


def analyze_density(D, window, react_r, contact, ep_len):
    traj = np.load(f"{D}/trajectories.npy")
    cmd  = np.load(f"{D}/commands.npy")
    obs  = np.load(f"{D}/obstacle_positions.npy")
    goal = np.load(f"{D}/goal_positions.npy")
    s2g  = np.load(f"{D}/steps_to_goal.npy")
    n_succ = n_coll = n_to = 0
    pre_yaw_abs, pre_yaw_std, pre_vx = [], [], []
    react_windows, dropoffs = [], []
    straight_in = 0
    for ep in range(traj.shape[0]):
        p = traj[ep]
        t = freeze_step(p)
        if t < 5:
            n_to += 1
            continue
        clr_term = float(np.min(np.linalg.norm(obs[ep] - p[t], axis=1)))
        if s2g[ep] < ep_len - 1:
            n_succ += 1
            continue
        if t < ep_len - 20 and clr_term < contact:
            n_coll += 1
        else:
            n_to += 1
            continue
        lo = max(0, t - window)
        win = cmd[ep, lo:t]
        if len(win) < 5:
            continue
        yaw, vx = win[:, 2], win[:, 0]
        pre_yaw_abs.append(float(np.mean(np.abs(yaw))))
        pre_yaw_std.append(float(np.std(yaw)))
        pre_vx.append(float(np.mean(vx)))
        hit = obs[ep, np.argmin(np.linalg.norm(obs[ep] - p[t], axis=1))]
        dpath = np.linalg.norm(p[:t + 1] - hit, axis=1)
        seg_start = t
        for k in range(t, -1, -1):
            if dpath[k] <= react_r:
                seg_start = k
            else:
                break
        react_windows.append(int(t - seg_start))
        if t - seg_start >= 2:
            dropoffs.append(float((dpath[seg_start] - dpath[t]) / (t - seg_start)))
        if np.std(yaw) < 0.10:
            straight_in += 1

    def ms(a):
        a = np.array(a, dtype=float)
        return dict(mean=float(a.mean()), std=float(a.std()), n=int(len(a))) if len(a) else dict(mean=None, std=None, n=0)

    return dict(
        n_success=n_succ, n_collision=n_coll, n_timeout=n_to,
        pre_impact_yaw_abs=ms(pre_yaw_abs), pre_impact_yaw_std=ms(pre_yaw_std),
        pre_impact_vx=ms(pre_vx), reaction_window_steps=ms(react_windows),
        clearance_dropoff_m_per_step=ms(dropoffs),
        straight_in_fraction=(straight_in / n_coll) if n_coll else None,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="density-sweep dir with intensity_<d>/ subdirs")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--densities", default="", help="comma list e.g. 0.12,0.16 (default: all found)")
    ap.add_argument("--window", type=int, default=30, help="pre-impact window (steps)")
    ap.add_argument("--react-radius", type=float, default=1.5, help="obstacle-in-range radius (m)")
    ap.add_argument("--contact-dist", type=float, default=0.65, help="collision clearance threshold (m)")
    ap.add_argument("--episode-length", type=int, default=3000)
    args = ap.parse_args()

    dens = find_densities(args.eval_dir)
    if args.densities:
        want = {float(x) for x in args.densities.split(",")}
        dens = [(v, d) for v, d in dens if v in want]
    if not dens:
        raise SystemExit(f"no intensity_<d>/ dirs under {args.eval_dir}")

    result = dict(eval_dir=args.eval_dir, params=vars(args), by_density={})
    print(f"{'dens':>5} {'succ':>4} {'coll':>4} {'to':>3} | {'preYawAbs':>9} {'preYawStd':>9} "
          f"{'preVx':>6} | {'reactWin':>8} {'dropoff':>8} {'straightIn':>10}")
    for v, D in dens:
        r = analyze_density(D, args.window, args.react_radius, args.contact_dist, args.episode_length)
        result["by_density"][f"{v}"] = r
        ya, ys = r["pre_impact_yaw_abs"]["mean"], r["pre_impact_yaw_std"]["mean"]
        vx, rw = r["pre_impact_vx"]["mean"], r["reaction_window_steps"]["mean"]
        do, si = r["clearance_dropoff_m_per_step"]["mean"], r["straight_in_fraction"]
        fmt = lambda x, w, p: (f"{x:>{w}.{p}f}" if x is not None else f"{'NA':>{w}}")
        print(f"{v:>5.2f} {r['n_success']:>4} {r['n_collision']:>4} {r['n_timeout']:>3} | "
              f"{fmt(ya,9,3)} {fmt(ys,9,3)} {fmt(vx,6,3)} | {fmt(rw,8,1)} {fmt(do,8,4)} {fmt(si,10,2)}")
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
