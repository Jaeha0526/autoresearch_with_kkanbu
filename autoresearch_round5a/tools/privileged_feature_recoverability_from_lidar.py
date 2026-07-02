"""Privileged-feature recoverability from the deployed LIDAR.

PURPOSE
-------
Tests whether a PRIVILEGED geometric feature that a critic (or any privileged
channel) was given is actually RECOVERABLE from the deployed LIDAR-only actor's
observation at decision-relevant states -- i.e. whether a privileged-critic /
privileged-feature gain is a DEPLOYABLE lever for the LIDAR-only student, or a
privileged-only ceiling that will not transfer.

It reconstructs the env's exact N-beam 360-deg LIDAR raycast (matching
src/navigation/utils/lidar_simulation*.py: angles = linspace(0, 2*pi, num_beams,
endpoint=False), circular obstacles of radius `obstacle_radius`, capped at
`max_range`) from a saved eval bundle's `obstacle_positions.npy` + `trajectories.npy`,
and compares the LIDAR-recovered nearest-obstacle SURFACE distance against the TRUE
nearest-surface distance the privileged feature encoded, at tight-gap decision states.

Because the scan spans the full 2*pi, the SET of beam directions is heading-independent
up to a phase offset, so robot heading need not be saved; the probe phase-averages over
`--phases` offsets to bound the heading-aliasing.

This implements the "privileged k=1 nearest-clearance" case (the binding tight-gap
decision). Occlusion makes k>=2 an upper bound only -- not measured here.

INPUT
-----
--eval-dir : a single-density eval dir containing obstacle_positions.npy (E, M, 2),
             trajectories.npy (E, T, 2), steps_to_goal.npy (E,). Padded/unspawned
             obstacle slots are assumed at large-negative coords (<= -500) and dropped.
--output   : JSON path for the metrics.

OUTPUT (JSON + stdout)
----------------------
correlation(true, lidar), aliasing error (mean/median/p90), recoverable-%, miss-%
(aliased-away), the same for very-tight gaps, and the analytic guaranteed-hit range.
correlation ~1.0 + ~0 aliasing + ~0 miss => the privileged feature is NOT genuinely
privileged (it lives in the deployed sensor) => the gain is a deployable lever.

APPLICABLE WHEN
---------------
A privileged-critic / privileged-feature gain needs a deployability test: any
asymmetric-actor-critic or privileged-distillation slot where you must decide if the
win can transfer to the LIDAR-only student.
"""
import argparse
import glob
import json
import math
import os

import numpy as np


def real_obstacles(o, pad_thresh=-500.0):
    o = np.asarray(o, dtype=float)
    return o[o[:, 0] > pad_thresh]


def lidar_min_surface(p, O, phase, num_beams, max_range, r_obs):
    """min over beams (360deg @ given phase) of ray->circle surface-hit distance, else max_range."""
    ang = np.linspace(0, 2 * np.pi, num_beams, endpoint=False) + phase
    u = np.stack([np.cos(ang), np.sin(ang)], axis=1)            # (B,2)
    rel = O - p                                                  # (M,2)
    t_ca = np.einsum('bd,md->bm', u, rel)                        # (B,M) along-beam projection
    d2 = (np.linalg.norm(rel, axis=1) ** 2)[None, :] - t_ca ** 2  # (B,M) perp dist^2
    hit = (t_ca > 0) & (d2 <= r_obs ** 2)
    t_hc = np.sqrt(np.clip(r_obs ** 2 - d2, 0, None))
    dist = np.where(hit, t_ca - t_hc, max_range)
    dist = np.clip(dist, 0, max_range)
    return dist.min(axis=1).min()                                # nearest surface the scan sees


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="single-density eval dir with obstacle_positions/trajectories/steps_to_goal .npy")
    ap.add_argument("--output", required=True, help="JSON output path")
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--tight", type=float, default=1.5,
                    help="decision-window: only states with true nearest-surface clearance < this (m)")
    ap.add_argument("--very-tight", type=float, default=0.6)
    ap.add_argument("--step-sub", type=int, default=5, help="timestep subsample stride")
    ap.add_argument("--phases", type=int, default=6, help="heading-phase offsets to average (aliasing bound)")
    ap.add_argument("--max-states", type=int, default=4000)
    args = ap.parse_args()

    def _load(name):
        f = os.path.join(args.eval_dir, name)
        if not os.path.exists(f):
            hits = glob.glob(os.path.join(args.eval_dir, "**", name), recursive=True)
            if not hits:
                raise FileNotFoundError(f"{name} not found under {args.eval_dir}")
            f = hits[0]
        return np.load(f, allow_pickle=True)

    obs = _load("obstacle_positions.npy")
    traj = _load("trajectories.npy")
    s2g = _load("steps_to_goal.npy")

    r_obs = args.obstacle_radius
    phases = np.linspace(0, 2 * np.pi / args.num_beams, args.phases, endpoint=False)

    true_c, lidar_c = [], []
    for ep in range(len(traj)):
        O = real_obstacles(obs[ep])
        if len(O) == 0:
            continue
        T = np.asarray(traj[ep], dtype=float)
        end = int(s2g[ep]) if 0 < s2g[ep] < len(T) else len(T) - 1
        for t in range(0, end, args.step_sub):
            p = T[t]
            true_surf = np.linalg.norm(O - p, axis=1).min() - r_obs
            if true_surf > args.tight:
                continue
            lm = np.mean([lidar_min_surface(p, O, ph, args.num_beams, args.max_range, r_obs)
                          for ph in phases])
            true_c.append(true_surf)
            lidar_c.append(lm)
            if len(true_c) >= args.max_states:
                break
        if len(true_c) >= args.max_states:
            break

    true_c = np.array(true_c)
    lidar_c = np.array(lidar_c)
    err = lidar_c - true_c
    miss = lidar_c >= (args.max_range - 0.01)
    vt = true_c < args.very_tight
    beam_spc = 2 * math.pi / args.num_beams
    d_guaranteed = r_obs / math.sin(beam_spc / 2)

    res = {
        "eval_dir": args.eval_dir,
        "n_states": int(len(true_c)),
        "true_clearance": {"mean": float(true_c.mean()), "median": float(np.median(true_c)),
                           "min": float(true_c.min())},
        "lidar_recovered": {"mean": float(lidar_c.mean()), "median": float(np.median(lidar_c))},
        "correlation": float(np.corrcoef(true_c, lidar_c)[0, 1]),
        "aliasing_error": {"mean": float(err.mean()), "median": float(np.median(err)),
                           "p90": float(np.percentile(err, 90))},
        "recoverable_pct": float((~miss).mean() * 100),
        "miss_pct": float(miss.mean() * 100),
        "very_tight": {
            "threshold_m": args.very_tight, "n": int(vt.sum()),
            "correlation": float(np.corrcoef(true_c[vt], lidar_c[vt])[0, 1]) if vt.sum() > 1 else None,
            "aliasing_err_median": float(np.median(err[vt])) if vt.sum() else None,
            "miss_pct": float(miss[vt].mean() * 100) if vt.sum() else None,
        },
        "analytic_guaranteed_hit_range_m": float(d_guaranteed),
        "beam_spacing_deg": float(math.degrees(beam_spc)),
        "verdict_hint": ("RECOVERABLE -> privileged feature is in the deployed sensor (deployable lever)"
                         if float(np.corrcoef(true_c, lidar_c)[0, 1]) > 0.95 and miss.mean() < 0.05
                         else "PARTIALLY/NOT recoverable -> possible privileged-only ceiling"),
    }
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
