"""egocentric_bearing_sector_labeler.py

Stripped, taxonomy-FREE geometric primitive: for each eval episode's START pose,
compute which egocentric bearing SECTORS (front / left / right, or a caller-supplied
sector set) contain a NEAR obstacle, directly from the saved rollout geometry
(trajectories + obstacle_positions) — no env LIDAR sim and no checkpoint needed.

This is deliberately ONLY the bearing-occupancy primitive. It returns, per episode,
the boolean near-occupancy of each sector and the per-sector minimum surface
clearance. It does NOT impose any motif taxonomy or metric split — the CALLER
decides how to combine sectors into labels (e.g. a GATE conjunction
left&right&!front) and what metric to split. Keeping the taxonomy out of the tool
is intentional: the motif/label scheme is usually experiment-specific, whereas
"which way, and how near, are the obstacles around the robot at decision time" is
universal.

Sector convention matches the V5 egocentric LIDAR (beam 0 = straight ahead, +CCW):
front = bearing 0, left = +90 deg, right = +270 deg (== -90), each a fan of
half-width --sector-half-deg. NEAR = an obstacle whose angular extent overlaps the
sector fan AND whose SURFACE is within --reactive-radius metres. Heading at the
start pose is estimated from the first non-trivial displacement.

INPUT: a single density's eval dir (intensity_<DEN>) holding trajectories.npy and
obstacle_positions.npy (the standard V5 main.py-evaluate bundle).
OUTPUT (JSON): per-episode sector near-occupancy + per-sector min clearance, plus
aggregate per-sector occupancy fractions.

CPU-only, pure numpy. Promoted (stripped to the geometric core, per kkanbu's
register-turn guidance) from d07-B2 reanalysis_turn_1.py.
"""
from __future__ import annotations

import argparse
import json
import os
import numpy as np

DEFAULT_SECTORS_DEG = {"front": 0.0, "left": 90.0, "right": 270.0}


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def sector_occupancy(eval_dir, sectors_deg=None, reactive_radius=3.5,
                     sector_half_deg=28.125, obst_r=0.3):
    """Return (names, near_bool (E,K), min_clr (E,K)) for the episode start poses.

    near[e,k] = some obstacle's angular extent overlaps sector k's fan AND its
    surface is within `reactive_radius` m of the robot start.
    min_clr[e,k] = minimum surface clearance over obstacles whose bearing falls in
    sector k (inf if none).
    """
    sectors_deg = sectors_deg or DEFAULT_SECTORS_DEG
    names = list(sectors_deg)
    centers = np.deg2rad([sectors_deg[n] for n in names])
    half = np.deg2rad(sector_half_deg)
    traj = np.load(os.path.join(eval_dir, "trajectories.npy"))
    obs = np.load(os.path.join(eval_dir, "obstacle_positions.npy"))
    E = traj.shape[0]
    near = np.zeros((E, len(names)), dtype=bool)
    min_clr = np.full((E, len(names)), np.inf)
    for e in range(E):
        pos = traj[e, 0]
        head = 0.0
        for t in range(1, 11):
            d = traj[e, t] - traj[e, 0]
            if np.linalg.norm(d) > 1e-3:
                head = float(np.arctan2(d[1], d[0])); break
        op = obs[e]
        fin = np.isfinite(op).all(1) & (np.abs(op) < 1e3).all(1)
        op = op[fin]
        if op.shape[0] == 0:
            continue
        dx = op[:, 0] - pos[0]; dy = op[:, 1] - pos[1]
        dc = np.hypot(dx, dy)
        surf = dc - obst_r
        bearing = _wrap(np.arctan2(dy, dx) - head)
        ang_half = np.arcsin(np.clip(obst_r / np.maximum(dc, obst_r + 1e-6), 0, 1))
        for k, c in enumerate(centers):
            in_sector = np.abs(_wrap(bearing - c)) < (half + ang_half)
            if in_sector.any():
                min_clr[e, k] = float(surf[in_sector].min())
                near[e, k] = bool((surf[in_sector] < reactive_radius).any())
    return names, near, min_clr


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="single density's eval dir (intensity_<DEN>)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--reactive-radius", type=float, default=3.5)
    ap.add_argument("--sector-half-deg", type=float, default=28.125)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--sectors", default="front:0,left:90,right:270",
                    help="comma-separated name:center_deg list (beam0=fwd,+CCW)")
    args = ap.parse_args()
    sectors = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in args.sectors.split(",")}
    names, near, min_clr = sector_occupancy(
        args.eval_dir, sectors, args.reactive_radius, args.sector_half_deg, args.obstacle_radius)
    occ = {n: float(near[:, k].mean()) for k, n in enumerate(names)}
    print(f"per-sector near-occupancy fraction (n={near.shape[0]} episodes): {occ}")
    out = dict(sectors=names, near_occupancy_fraction=occ,
               per_episode_near=near.astype(int).tolist(),
               per_episode_min_clearance=np.where(np.isfinite(min_clr), min_clr, None).tolist())
    json.dump(out, open(args.output, "w"), indent=2, default=lambda x: None)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
