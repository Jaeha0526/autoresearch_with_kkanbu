"""Per-density behavioral-modulation + collision-geometry analysis for a V5
six-density eval directory.

Purpose
-------
Given a density-sweep eval output dir (the per-`intensity_*` layout written by
`main.py evaluate`, each holding `commands.npy`, `trajectories.npy`,
`obstacle_positions.npy`, `goal_positions.npy`), characterise HOW the policy
behaves as obstacle density rises — independent of the headline success rate:

  - behavioral modulation: forward speed, lateral, yaw magnitude, command
    smoothness, path length, path efficiency (straight/traveled), split by
    success vs failure episodes;
  - collision geometry: closest center-to-center approach to the nearest active
    obstacle, split success vs collision, plus the fractional path position of
    the closest approach in collision episodes.

The "density-blind controller" signature is: forward speed ~flat across density,
path efficiency ~flat (straight paths), and the success-episode closest-approach
clearance collapsing toward a constant collision distance as density rises.

Input
-----
--eval-dir : a seed's density-sweep dir containing intensity_<d>/ subdirs
             (e.g. .../eval/seed_1/density). Reads the per-density .npy arrays.
--success-radius : final-distance-to-goal threshold (m) defining success (0.6).
--output : JSON path for the per-density metric rows.

Output
------
JSON: {"behavior": [...per density...], "clearance": [...per density...]}, and a
printed table. CPU-only, seconds.

Applicable when
---------------
Any density-sweep eval (any paradigm/stream) where you want to explain a success
curve mechanistically — does the policy adapt to clutter or run a fixed control
law? Schema dependency: the per-`intensity_*` `.npy` episode arrays
(commands/trajectories/obstacle_positions/goal_positions). Obstacle padding sentinel
assumed to be a large-negative x (≤ -999); adjust --pad-thresh otherwise.
"""
import argparse, glob, json, os
import numpy as np


def episode_len(traj_ep):
    d = np.linalg.norm(np.diff(traj_ep, axis=0), axis=1)
    moving = d > 1e-4
    return int(np.max(np.where(moving)[0])) + 1 if moving.any() else 1


def active_obstacles(ob_ep, pad_thresh):
    return ob_ep[ob_ep[:, 0] > pad_thresh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True,
                    help="density-sweep dir containing intensity_<d>/ subdirs")
    ap.add_argument("--output", required=True)
    ap.add_argument("--success-radius", type=float, default=0.6)
    ap.add_argument("--pad-thresh", type=float, default=-999.0)
    args = ap.parse_args()

    dens_dirs = sorted(glob.glob(os.path.join(args.eval_dir, "intensity_*")))
    behavior, clearance = [], []
    print(f"{'delta':>7} {'succ%':>6} {'n_obst':>7} {'fwd(s)':>7} {'fwd(f)':>7} "
          f"{'|yaw|(s)':>8} {'smooth':>7} {'eff(s)':>7} {'clr_s':>7} {'clr_c':>7}")
    for dd in dens_dirs:
        tag = os.path.basename(dd).replace("intensity_", "")
        dv = float(tag.replace("_", "."))
        if not os.path.exists(f"{dd}/commands.npy"):
            print(f"  (skip {tag}: no commands.npy — incomplete eval dir)"); continue
        cmd = np.load(f"{dd}/commands.npy"); traj = np.load(f"{dd}/trajectories.npy")
        obst = np.load(f"{dd}/obstacle_positions.npy"); goal = np.load(f"{dd}/goal_positions.npy")
        n = cmd.shape[0]
        fwd_s, fwd_f, yaw_s, lat_s, smo_s, plen_s, eff_s = ([] for _ in range(7))
        clr_s, clr_c, cfrac, nob = [], [], [], []
        nsucc = 0
        for i in range(n):
            T = episode_len(traj[i]); c = cmd[i, :T]; pos = traj[i, :T + 1]
            ob = active_obstacles(obst[i], args.pad_thresh); nob.append(len(ob))
            is_s = np.linalg.norm(pos[-1] - goal[i]) < args.success_radius
            nsucc += is_s
            (fwd_s if is_s else fwd_f).append(float(np.mean(c[:, 0])))
            if is_s:
                yaw_s.append(float(np.mean(np.abs(c[:, 2]))))
                lat_s.append(float(np.mean(np.abs(c[:, 1]))))
                smo_s.append(float(np.mean(np.abs(np.diff(c, axis=0)))))
                plen = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
                straight = float(np.linalg.norm(pos[0] - goal[i]))
                plen_s.append(plen); eff_s.append(straight / plen if plen > 0 else np.nan)
            if len(ob):
                step = max(1, len(pos) // 400); ps = pos[::step]
                psm = np.linalg.norm(ps[:, None, :] - ob[None, :, :], axis=2).min(axis=1)
                (clr_s if is_s else clr_c).append(float(psm.min()))
                if not is_s:
                    cfrac.append(float(np.argmin(psm) / max(1, len(psm) - 1)))
        m = lambda a: float(np.mean(a)) if len(a) else float("nan")
        brow = dict(delta=dv, success_pct=100 * nsucc / n, n_obstacles=m(nob),
                    fwd_success=m(fwd_s), fwd_fail=m(fwd_f), yaw_success=m(yaw_s),
                    lat_success=m(lat_s), smoothness=m(smo_s), path_len=m(plen_s),
                    path_eff=m(eff_s))
        crow = dict(delta=dv, closest_success=m(clr_s), collision_dist=m(clr_c),
                    collision_pathfrac=m(cfrac))
        behavior.append(brow); clearance.append(crow)
        print(f"{dv:>7.3f} {brow['success_pct']:>6.1f} {brow['n_obstacles']:>7.1f} "
              f"{brow['fwd_success']:>7.3f} {brow['fwd_fail']:>7.3f} {brow['yaw_success']:>8.3f} "
              f"{brow['smoothness']:>7.4f} {brow['path_eff']:>7.3f} "
              f"{crow['closest_success']:>7.3f} {crow['collision_dist']:>7.3f}")
    json.dump({"behavior": behavior, "clearance": clearance}, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
