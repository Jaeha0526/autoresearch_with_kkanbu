"""GOAL-GEOMETRY SAMPLING-ARTIFACT guard for a nav density eval.

PURPOSE
  A success-by-distance curve that is NON-MONOTONE (e.g. a success bump at one distance bin
  between two troughs) is often read as a behavioral effect when it is really a goal-geometry
  SAMPLING artifact: the handful of episodes that happened to land in that bin had clearable
  routes. This tool bins episodes by initial goal distance and, per bin, reports success% AND
  the mean path min-obstacle-clearance for FAILED vs SUCCESSFUL episodes. If failures are
  uniformly tight-clearance across all bins (and success tracks clearance, not distance), the
  success-by-distance structure is a sampling fluke, not a distance effect.

INPUT
  One or more eval bundle dirs (--eval-dirs comma list), each a single density/intensity_* dir
  holding trajectories.npy, obstacle_positions.npy, goal_positions.npy, steps_to_goal.npy, metrics.json.

OUTPUT
  JSON + stdout: per initial-distance bin -> n, success%, mean min-clearance (fail) and (success).

APPLICABLE WHEN
  Before attributing a success-by-distance (or any binned-success) bump to behavior -- the sibling
  of two_arm_eval_provenance.py: both exist to stop you believing a number that is really a
  sampling fluke. Promoted from d11-B2 turn-2 (goal-geometry artifact check).
"""
import argparse, json, os
import numpy as np


def last_move(tr, eps=1e-3):
    d = np.linalg.norm(np.diff(tr, axis=0), axis=1)
    mv = np.where(d > eps)[0]
    return int(mv[-1]) if len(mv) else 0


def valid_obs(ob):
    v = ob[np.isfinite(ob).all(1)]
    return v[np.linalg.norm(v, axis=1) < 100]


def min_clear(tr_e, ob_e, stride=5):
    obs = valid_obs(ob_e)
    if len(obs) == 0:
        return np.nan
    T = last_move(tr_e)
    pts = tr_e[:T + 1:stride]
    return float(np.min([np.min(np.linalg.norm(obs - p, axis=1)) for p in pts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", required=True, help="comma list of single density/intensity_* eval dirs")
    ap.add_argument("--bins", default="0,5,10,15,20,25,30", help="initial-distance bin edges (m)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dirs = [d.strip() for d in args.eval_dirs.split(",")]
    edges = [float(x) for x in args.bins.split(",")]
    ec = json.load(open(os.path.join(dirs[0], "metrics.json"))).get("env_config", {})
    EP = ec.get("episode_length", 3000)

    init, succ, fc_by, sc_by = [], [], {}, {}  # accumulate clearance per bin
    rows = {f"{edges[i]:g}-{edges[i+1]:g}m": dict(n=0, succ=0, fclear=[], sclear=[]) for i in range(len(edges) - 1)}
    for ed in dirs:
        tr = np.load(os.path.join(ed, "trajectories.npy"))
        ob = np.load(os.path.join(ed, "obstacle_positions.npy"))
        gp = np.load(os.path.join(ed, "goal_positions.npy"))
        st = np.load(os.path.join(ed, "steps_to_goal.npy"))
        d0 = np.linalg.norm(tr[:, 0, :] - gp, axis=1)
        ok = st < EP
        for e in range(len(tr)):
            bi = np.searchsorted(edges, d0[e], side="right") - 1
            if bi < 0 or bi >= len(edges) - 1:
                continue
            key = f"{edges[bi]:g}-{edges[bi+1]:g}m"
            r = rows[key]; r["n"] += 1; r["succ"] += int(ok[e])
            mc = min_clear(tr[e], ob[e])
            (r["sclear"] if ok[e] else r["fclear"]).append(mc)

    out = {}
    print("bin            n  succ%  fail_minclear  succ_minclear")
    for key, r in rows.items():
        if r["n"] == 0:
            continue
        sr = 100 * r["succ"] / r["n"]
        fm = float(np.nanmean(r["fclear"])) if r["fclear"] else None
        sm = float(np.nanmean(r["sclear"])) if r["sclear"] else None
        out[key] = dict(n=r["n"], success_pct=round(sr, 1),
                        fail_minclear=round(fm, 3) if fm is not None else None,
                        succ_minclear=round(sm, 3) if sm is not None else None)
        print(f"{key:12s} {r['n']:3d}  {sr:5.1f}  {('%.2f'%fm) if fm is not None else '  - ':>11}   {('%.2f'%sm) if sm is not None else '  - '}")
    json.dump(out, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
