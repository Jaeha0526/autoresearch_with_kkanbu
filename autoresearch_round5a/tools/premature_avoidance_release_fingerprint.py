#!/usr/bin/env python3
"""premature_avoidance_release_fingerprint.py

Mechanistic discriminator for collision-dominated navigation failures: separates
PREMATURE AVOIDANCE RELEASE / goal-pull from "failure to avoid" and from a
memory/oscillation deficit, on a standard V5 evaluator density-sweep bundle.

The fingerprint (per episode, in the close-range window clearance in
[--win-lo, --win-hi] m to the RELEVANT obstacle): the SIGN of the deflection
derivative conjoined with whether the obstacle is still closing —
    premature_release := (d|heading - goal_bearing|/dstep < 0) AND (d clr/dstep < 0)
i.e. the heading rotates BACK toward the goal while the obstacle is still
approaching. This cannot be faked by a peripheral near-miss (no closing obstacle
to release against), which is why it beats a raw retention ratio.

It contrasts COLLISION vs SUCCESS episodes:
  - release-conjunction fraction (collisions >> successes == premature release),
  - mean close-range d|defl|/dstep and d clr/dstep (the discriminator: in
    collisions the obstacle is still closing while heading returns to goal; in
    successes the obstacle is already RECEDING by the close window),
  - committed-episode retention ratio = mean |defl|<1.0m / peak |defl|, only on
    episodes that actually committed an evasive bend (peak > --commit-peak) — a
    readable secondary (noisy where successes never commit a real bend).

Deflection uses the EXECUTED path: |heading - goal_bearing| with heading = motion
direction (valid for unicycle / pure-pursuit policies where vy===0; the executed
path is the deterministic output of waypoints->pure-pursuit, so a path that never
holds its bend reflects a plan that re-commits to goal). For a holonomic policy
with nonzero vy, heading-from-motion still tracks travel direction.

First used on pil_trajectory-B1: release-conjunction fired in ~61-64% of collisions
vs ~28-32% of successes at d0.12/d0.16 -> the dense-tier failure is close-range
goal-pull (a SPATIAL plan-horizon deficit), explaining why action-history k=1
(temporal context) could not lift the dense tiers.

INPUT  : --eval-dir density-sweep dir with intensity_<d>/ subdirs (trajectories.npy,
         commands.npy[vx,vy,vyaw], obstacle_positions.npy, goal_positions.npy,
         steps_to_goal.npy).
OUTPUT : --output JSON, per density, success vs collision.

CPU-only numpy. Seconds per sweep.
"""
import argparse, json, os, re, glob
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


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


def record(p, obs, goal, s2g_ep, ep_len, contact, win_lo, win_hi, commit_peak):
    t = freeze_step(p)
    if t < 8:
        return None
    clr_term = float(np.min(np.linalg.norm(obs - p[t], axis=1)))
    if s2g_ep < ep_len - 1:
        outcome = "success"
        dist_all = np.linalg.norm(obs[None] - p[:t + 1, None], axis=2)
        rel = obs[np.argmin(dist_all.min(axis=0))]
    elif t < ep_len - 20 and clr_term < contact:
        outcome = "collision"
        rel = obs[np.argmin(np.linalg.norm(obs - p[t], axis=1))]
    else:
        return None
    vel = np.diff(p[:t + 1], axis=0)
    spd = np.linalg.norm(vel, axis=1)
    heading = np.arctan2(vel[:, 1], vel[:, 0])
    pos = p[:t]
    gb = np.arctan2(goal[1] - pos[:, 1], goal[0] - pos[:, 0])
    defl = np.abs(wrap(heading - gb))
    clr = np.linalg.norm(pos - rel, axis=1)
    valid = spd > 1e-3
    peak = float(defl[valid & (clr < 2.5)].max()) if (valid & (clr < 2.5)).any() else 0.0
    m = valid & (clr >= win_lo) & (clr <= win_hi)
    release = False
    slope_defl = slope_clr = retention = np.nan
    if m.sum() >= 4:
        idx = np.where(m)[0]
        splits = np.where(np.diff(idx) > 3)[0]
        seg = idx if len(splits) == 0 else idx[splits[-1] + 1:]
        if len(seg) >= 4:
            st = np.arange(len(seg))
            slope_defl = float(np.polyfit(st, defl[seg], 1)[0])
            slope_clr = float(np.polyfit(st, clr[seg], 1)[0])
            release = (slope_defl < 0) and (slope_clr < 0)
    near = valid & (clr < 1.0)
    if peak > commit_peak and near.any():
        retention = float(defl[near].mean() / peak)
    return dict(outcome=outcome, release=release, slope_defl=slope_defl,
                slope_clr=slope_clr, peak=peak, retention=retention)


def analyze_density(D, args):
    traj = np.load(f"{D}/trajectories.npy")
    obs = np.load(f"{D}/obstacle_positions.npy")
    goal = np.load(f"{D}/goal_positions.npy")
    s2g = np.load(f"{D}/steps_to_goal.npy")
    recs = [r for ep in range(traj.shape[0])
            if (r := record(traj[ep], obs[ep], goal[ep], s2g[ep], args.episode_length,
                            args.contact_dist, args.win_lo, args.win_hi, args.commit_peak))]
    grp = {}
    for outc in ("success", "collision"):
        lst = [r for r in recs if r["outcome"] == outc]
        rel = [r["release"] for r in lst if not np.isnan(r["slope_defl"])]
        sd = np.array([r["slope_defl"] for r in lst]); sd = sd[~np.isnan(sd)]
        sc = np.array([r["slope_clr"] for r in lst]); sc = sc[~np.isnan(sc)]
        ret = np.array([r["retention"] for r in lst]); ret = ret[~np.isnan(ret)]
        grp[outc] = dict(
            n=len(lst),
            release_fraction=(float(np.mean(rel)) if rel else None),
            n_release_eval=len(rel),
            mean_d_defl_dstep=(float(sd.mean()) if len(sd) else None),
            mean_d_clr_dstep=(float(sc.mean()) if len(sc) else None),
            committed_retention=(float(ret.mean()) if len(ret) else None),
            n_committed=len(ret),
        )
    return grp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--densities", default="", help="comma list (default: all found)")
    ap.add_argument("--win-lo", type=float, default=0.7, help="close-range window inner clearance (m)")
    ap.add_argument("--win-hi", type=float, default=1.5, help="close-range window outer clearance (m)")
    ap.add_argument("--commit-peak", type=float, default=0.40, help="peak |defl| (rad) to count as a committed bend")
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
    for v, D in dens:
        g = analyze_density(D, args)
        result["by_density"][f"{v}"] = g
        s, c = g["success"], g["collision"]
        f = lambda x, p=2: (f"{x:.{p}f}" if x is not None else "NA")
        print(f"d{v}: succ n={s['n']} release={f(s['release_fraction'])} dClr={f(s['mean_d_clr_dstep'],4)} | "
              f"coll n={c['n']} release={f(c['release_fraction'])} dClr={f(c['mean_d_clr_dstep'],4)} "
              f"retention={f(c['committed_retention'])}")
    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
