#!/usr/bin/env python
"""demo_vs_policy_alignment_fork.py

THE FORK TEST: when an imitation/offline policy fails far from the goal, is the
ceiling in the DATA (the demonstrations themselves lose the goal / route
ambiguously) or in the LEARNER (the value/policy fails to reproduce a clean
target)? This is the single most decisive attribution question across every
imitation/offline stream (pil_control, pil_trajectory, offline_rl, d06-d11):
it tells you whether to fix the dataset or the method.

It computes the DEMONSTRATION dataset's own goal-heading alignment vs
distance-to-goal and (optionally) overlays the LEARNED policy's alignment vs
distance-to-goal from an eval density-sweep dir.

Demo alignment = cos( theta_waypoint - theta_goal ):
  theta_waypoint = atan2(wp_y, wp_x) of the FIRST waypoint (trajectories[:,0:2],
                   robot-body frame relative displacement).
  theta_goal     = goal bearing from obs[:, --goal-bearing-col] * --bearing-scale
                   (V5 default: normalized_heading in [-1,1], scale=pi, 0=ahead).
  distance       = obs[:, --goal-dist-col] * --reference-distance (V5 default:
                   clip(dist/reference_distance,0,1), reference_distance=30*sqrt(2)).
Sanity: near-goal demo alignment should be ~1 (validates the shared frame).

READING: if demo alignment stays high at range while policy alignment collapses
(gap widens with distance) => LEARNING / value-representation gap (recoverable;
stay in-paradigm, attack the target/representation). If the demo ALSO decays at
range => data-coverage / target-ambiguity cap (fix the dataset).

Usage:
  python demo_vs_policy_alignment_fork.py \
      --demo-hdf5 data/imitation/astar_traj_frac_f21.hdf5 \
      [--eval-dirs <policy_arm_root> ...] [--policy-density 0.16] \
      [--reference-distance 42.426] [--goal-dist-col 0] [--goal-bearing-col 1] \
      [--bearing-scale 3.14159265] [--subsample 20] [--output out.json]
"""
import argparse, json, numpy as np
import _nav_eval_common as C

GBIN = [0, 3, 7, 12, 18, 1e9]; GLAB = ["<3", "3-7", "7-12", "12-18", ">18"]


def demo_alignment(h5path, refd, dcol, bcol, bscale, subsample):
    import h5py
    f = h5py.File(h5path, "r")
    obs = f["observations"]; traj = f["trajectories"]
    N = obs.shape[0]; chunk = 200000
    o_d = []; o_b = []; wx = []; wy = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N); sel = np.arange(s, e, subsample) - s
        ob = obs[s:e][sel]; tr = traj[s:e][sel]
        o_d.append(ob[:, dcol]); o_b.append(ob[:, bcol]); wx.append(tr[:, 0]); wy.append(tr[:, 1])
    o_d = np.concatenate(o_d); o_b = np.concatenate(o_b)
    wx = np.concatenate(wx); wy = np.concatenate(wy)
    theta_goal = o_b * bscale; theta_wp = np.arctan2(wy, wx)
    valid = np.hypot(wx, wy) > 1e-4
    align = np.cos(theta_wp - theta_goal); dist = o_d * refd
    curve = {}
    for i in range(5):
        m = valid & (dist >= GBIN[i]) & (dist < GBIN[i + 1])
        curve[GLAB[i]] = (float(align[m].mean()) if m.any() else None, int(m.sum()))
    return curve, len(o_d)


def policy_alignment(roots, dens):
    ag = {i: [] for i in range(5)}
    for root in roots:
        for arm in C.find_arm_dirs(root):
            d = C.load_intensity(arm, dens)
            if d is None:
                continue
            T = d["T"]; reached = C.reached_mask(d["traj"], d["goal"], d["s2g"], T)
            for e in range(d["cmd"].shape[0]):
                tr = d["traj"][e]; disp = np.diff(tr, axis=0); dl = np.linalg.norm(disp, axis=1)
                gdir = d["goal"][e] - tr[:T]; gl = np.linalg.norm(gdir, axis=1)
                aw = int(d["s2g"][e]) if reached[e] else T
                mv = (dl[:T] > 1e-3) & (np.arange(T) < aw) & (gl > 1e-6)
                if mv.sum() == 0:
                    continue
                cosv = (disp[:T][mv] * gdir[mv]).sum(1) / (dl[:T][mv] * gl[mv])
                gi = np.digitize(gl[mv], GBIN) - 1
                for i in range(5):
                    if (gi == i).any():
                        ag[i].append(cosv[gi == i].mean())
    return {GLAB[i]: (float(np.mean(ag[i])) if ag[i] else None) for i in range(5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-hdf5", required=True)
    ap.add_argument("--eval-dirs", nargs="*", default=None)
    ap.add_argument("--policy-density", default="0.16")
    ap.add_argument("--reference-distance", type=float, default=30 * 2 ** 0.5)
    ap.add_argument("--goal-dist-col", type=int, default=0)
    ap.add_argument("--goal-bearing-col", type=int, default=1)
    ap.add_argument("--bearing-scale", type=float, default=np.pi)
    ap.add_argument("--subsample", type=int, default=20)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    demo, n = demo_alignment(a.demo_hdf5, a.reference_distance, a.goal_dist_col,
                             a.goal_bearing_col, a.bearing_scale, a.subsample)
    pol = policy_alignment(a.eval_dirs, a.policy_density) if a.eval_dirs else None
    print(f"demo transitions sampled: {n}")
    print(f"\n{'dist-to-goal':>12} | {'demo_align':>10} | {'n':>8} |"
          + (" policy_align  gap" if pol else ""))
    for l in GLAB:
        da, dn = demo[l]
        line = f"{l:>12} | {da:10.3f} | {dn:8d} |"
        if pol and pol[l] is not None and da is not None:
            line += f" {pol[l]:10.3f}  {da - pol[l]:+.3f}"
        print(line)
    if pol:
        widen = [demo[l][0] - pol[l] for l in GLAB if demo[l][0] is not None and pol[l] is not None]
        print("\nverdict:", "LEARNING/value-representation gap (demo>>policy at range, fixable)"
              if widen and widen[-1] > 0.15 and widen[0] < widen[-1]
              else "inconclusive / possible data-coverage cap (inspect demo decay)")
    if a.output:
        json.dump({"demo": {l: demo[l][0] for l in GLAB}, "policy": pol}, open(a.output, "w"), indent=2)
        print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
