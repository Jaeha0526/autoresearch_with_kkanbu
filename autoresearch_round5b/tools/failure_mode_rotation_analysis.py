#!/usr/bin/env python3
"""failure_mode_rotation_analysis.py

Per-density FAILURE-MODE decomposition (success / collision / timeout / fall) + raw
NAVIGATION-LAW fingerprint (forward speed, stop-fraction, yaw activity, signed
clearance margin) for a candidate density-sweep eval, optionally diffed against an
anchor/baseline eval. Built to explain "curve ROTATION" results where composite barely
moves but per-density success rotates (one cell up, others down) — the success delta
alone hides WHY. Decomposing into collision vs timeout reveals whether a policy traded
collisions for hesitation/timeouts (a caution-dial mechanism) rather than genuinely
navigating better.

WHY THIS TOOL: success_rate alone cannot distinguish "fewer collisions" from "more
timeouts". The eval metrics.json already carries collision_rate / timeout_rate /
fall_rate (fractions); this tool surfaces them per density and (if raw arrays are
materialized) adds the behavioral law that drives them.

INPUT:
  --eval-dir   candidate eval dir. Either a single density dir parent (containing
               density/intensity_<D>/metrics.json) OR a parent containing seed_*/ subdirs
               (auto-averaged across seeds). Auto-detects 'density/intensity_<D>' and
               'intensity_<D>' layouts.
  --anchor-dir (optional) baseline eval dir, same layout -> prints rotation deltas.
  --output     JSON dump of the table.
  --no-behavior  skip the raw-array navigation-law pass (faster; or when arrays are
               git-LFS pointers / absent).

OUTPUT: printed tables + JSON {per_density:{D:{success,collision,timeout,...}},
        behavior:{D:{mean_fwd,stop_frac,mean_yaw,clr_p50_all/succ/fail}}, rotation:{...}}.

SCHEMA: reads metrics.json -> metrics.{success_rate,collision_rate,timeout_rate,fall_rate,
path_efficiency.mean,time_to_goal.mean,command_smoothness.overall} (rates are FRACTIONS;
scaled x100). Raw arrays (optional): commands.npy (N,T,3), trajectories.npy (N,T+1,2),
obstacle_positions.npy (N,M,2), goal_positions.npy (N,2). Success per episode is derived
as trajectory-min-dist-to-goal < goal_radius (default 0.5 m) which matches metrics
success_rate exactly on the V5 sweep.

APPLICABLE WHEN: diagnosing any density-sweep result whose composite is flat/ambiguous or
"rotated", or any candidate-vs-anchor behavioral comparison — especially to test a
collision<->timeout (caution) trade hypothesis. Schema-coupled to the V5 unified-eval
metrics.json (success in fractions). For the offline_rl/pil 'evaluation_results.json'
(success in percent) schema, point --eval-dir at a dir of metrics.json or extend _load.
"""
import argparse, glob, json, os
import numpy as np

DEFAULT_DENS = ["0_01", "0_02", "0_04", "0_08", "0_12", "0_16"]
ROBOT_R, OBST_R, GOAL_R = 0.3, 0.3, 0.5


def _density_dirs(root):
    """Return {density_label: dir} handling 'density/intensity_<D>' and 'intensity_<D>'."""
    out = {}
    for D in DEFAULT_DENS:
        for cand in (os.path.join(root, "density", f"intensity_{D}"),
                     os.path.join(root, f"intensity_{D}")):
            if os.path.isfile(os.path.join(cand, "metrics.json")):
                out[D] = cand
                break
    return out


def _seed_roots(eval_dir):
    seeds = sorted(glob.glob(os.path.join(eval_dir, "seed_*")))
    return seeds if seeds else [eval_dir]


def _load_metrics(d):
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    return dict(
        success=m["success_rate"] * 100,
        collision=m.get("collision_rate", float("nan")) * 100,
        timeout=m.get("timeout_rate", float("nan")) * 100,
        fall=m.get("fall_rate", float("nan")) * 100,
        path_eff=m.get("path_efficiency", {}).get("mean", float("nan")),
        ttg=m.get("time_to_goal", {}).get("mean", float("nan")),
        smooth=m.get("command_smoothness", {}).get("overall", float("nan")),
    )


def per_density(eval_dir):
    roots = _seed_roots(eval_dir)
    agg = {}
    for D in DEFAULT_DENS:
        rows = []
        for r in roots:
            dd = _density_dirs(r).get(D)
            if dd:
                rows.append(_load_metrics(dd))
        if rows:
            agg[D] = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
    return agg, roots


def behavior(roots, goal_r=GOAL_R, stride=5):
    out = {}
    for D in DEFAULT_DENS:
        fvx, stopf, fyaw, ca, cs, cf = [], [], [], [], [], []
        for r in roots:
            dd = _density_dirs(r).get(D)
            if not dd:
                continue
            try:
                cmd = np.load(os.path.join(dd, "commands.npy"), allow_pickle=True).astype(np.float32)
                traj = np.load(os.path.join(dd, "trajectories.npy"), allow_pickle=True).astype(np.float32)
                obst = np.load(os.path.join(dd, "obstacle_positions.npy"), allow_pickle=True).astype(np.float32)
                goal = np.load(os.path.join(dd, "goal_positions.npy"), allow_pickle=True).astype(np.float32)
            except Exception:
                continue  # LFS pointer / missing
            vx = cmd[:, :, 0]
            fvx.append(float(np.mean(np.abs(vx))))
            stopf.append(float(np.mean(np.abs(vx) < 0.1)))
            fyaw.append(float(np.mean(np.abs(cmd[:, :, 2]))))
            succ = np.sqrt(((traj - goal[:, None, :]) ** 2).sum(-1)).min(1) < goal_r
            T = traj[:, ::stride, :]
            clr = np.empty(traj.shape[0])
            for e in range(traj.shape[0]):
                d = np.sqrt(((T[e][:, None, :] - obst[e][None, :, :]) ** 2).sum(-1))
                clr[e] = d.min(1).min() - (OBST_R + ROBOT_R)
            ca.append(float(np.median(clr)))
            if succ.any():
                cs.append(float(np.median(clr[succ])))
            if (~succ).any():
                cf.append(float(np.median(clr[~succ])))
        if fvx:
            out[D] = dict(mean_fwd=np.mean(fvx), stop_frac=np.mean(stopf), mean_yaw=np.mean(fyaw),
                          clr_p50_all=np.mean(ca), clr_p50_succ=np.mean(cs) if cs else float("nan"),
                          clr_p50_fail=np.mean(cf) if cf else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--anchor-dir", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-behavior", action="store_true")
    ap.add_argument("--goal-radius", type=float, default=GOAL_R)
    args = ap.parse_args()

    cand, roots = per_density(args.eval_dir)
    res = {"per_density": cand}
    print(f"{'delta':>6} | {'succ':>6} {'coll':>6} {'tout':>6} {'fall':>5} {'peff':>6} {'ttg':>6}")
    for D in DEFAULT_DENS:
        if D in cand:
            c = cand[D]
            print(f"{D.replace('_','.'):>6} | {c['success']:6.1f} {c['collision']:6.1f} {c['timeout']:6.1f} "
                  f"{c['fall']:5.1f} {c['path_eff']:6.3f} {c['ttg']:6.0f}")

    if args.anchor_dir:
        anc, _ = per_density(args.anchor_dir)
        res["anchor"] = anc
        res["rotation"] = {}
        print(f"\nROTATION (candidate - anchor):  {'dSucc':>7} {'dColl':>7} {'dTout':>7}")
        for D in DEFAULT_DENS:
            if D in cand and D in anc:
                ds = cand[D]['success'] - anc[D]['success']
                dc = cand[D]['collision'] - anc[D]['collision']
                dt = cand[D]['timeout'] - anc[D]['timeout']
                res["rotation"][D] = dict(dSucc=ds, dColl=dc, dTout=dt)
                print(f"{D.replace('_','.'):>6} | {' '*8}{ds:+7.1f} {dc:+7.1f} {dt:+7.1f}")

    if not args.no_behavior:
        beh = behavior(roots, goal_r=args.goal_radius)
        if beh:
            res["behavior"] = beh
            print(f"\nNAV LAW: {'delta':>6} {'mean|vx|':>9} {'stopfrac':>9} {'mean|vyaw|':>11} "
                  f"{'clr_all':>8} {'clr_succ':>9} {'clr_fail':>9}")
            for D in DEFAULT_DENS:
                if D in beh:
                    b = beh[D]
                    print(f"{' '*8}{D.replace('_','.'):>6} {b['mean_fwd']:9.3f} {b['stop_frac']:9.3f} "
                          f"{b['mean_yaw']:11.3f} {b['clr_p50_all']:8.3f} {b['clr_p50_succ']:9.3f} {b['clr_p50_fail']:9.3f}")
        else:
            print("\n[behavior skipped: raw arrays absent or git-LFS pointers]")

    json.dump(res, open(args.output, "w"), indent=1)
    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
