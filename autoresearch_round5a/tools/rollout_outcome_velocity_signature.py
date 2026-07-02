"""rollout_outcome_velocity_signature.py

Reconstruct per-episode outcome {success, collision, timeout} for a V5 navigation
density-sweep eval directory from the SAVED rollouts (no re-eval, no checkpoint
reload), then report the per-class velocity-field + path-geometry signature.

WHY: this is the probe that SEPARATES the shared, locomotion-limited "frozen-brake"
collision ceiling (heading-aligned near-full-speed drive-in: high vx at contact, low
churn) from a paradigm-specific STALL failure (turn-and-crawl timeout: vx collapse,
high vyaw sign-change churn, sits in open clearance, no contact). The collision-vs-
timeout / drive-in-vs-turn-and-crawl split is a recurring, framework-level question
for ANY V5 sweep across paradigms (pure_rl / privileged_rl / offline_rl / pil_*).

INPUT: an eval directory that either (a) directly contains the saved arrays
  trajectories.npy (N,T+1,2), commands.npy (N,T,3 = vx,vy,vyaw), goal_positions.npy
  (N,2), obstacle_positions.npy (N,M,2), steps_to_goal.npy (N,), metrics.json ; OR
  (b) a parent 'density' dir containing intensity_<d>/ subdirs (use --density to pick,
  or 'all' to sweep every intensity present).

OUTPUT: JSON (--output) with, per density: reconstructed success/collision/timeout
  counts (+ the metrics.json rates for validation), and per-outcome-class means of the
  velocity-field / path-geometry signature (vx_mean, vy_absmean, vyaw_absmean,
  vyaw_signchg, circuitousness=path/straight, frac_closed, nearest_obstacle_at_end,
  stall_disp_last300, last_move_step). Also a coll:timeout ratio.

USAGE:
  python autoresearch_round5a/tools/rollout_outcome_velocity_signature.py \
      --eval-dir <.../eval/seed_1/density> --density all --output sig.json
  python autoresearch_round5a/tools/rollout_outcome_velocity_signature.py \
      --eval-dir <.../density/intensity_0_16> --output sig.json

APPLICABLE WHEN: you want to split a V5 density-sweep's failures into the shared
  frozen-brake collision ceiling vs paradigm-specific stall/timeout modes, or to
  attach a per-class velocity-field fingerprint to any density cell — without
  re-running eval. Requires the evaluator to have saved the per-episode arrays
  (trajectories/commands/obstacle_positions/steps_to_goal), which the unified
  main.py evaluate path writes under each intensity_<d>/ dir.
"""
import argparse, json, glob, os
from collections import Counter
import numpy as np

GOAL_R = 0.5          # env goal_radius
COLL_MARGIN = 0.15    # tolerance above robot_radius+obstacle_radius contact distance


def _last_move_step(t):
    disp = np.linalg.norm(np.diff(t, axis=0), axis=1)
    mv = np.where(disp > 1e-5)[0]
    return int(mv[-1]) if len(mv) else 0


def analyze_density(d, coll_dist=0.6, episode_len=None):
    traj = np.load(f"{d}/trajectories.npy")
    cmds = np.load(f"{d}/commands.npy")
    stg = np.load(f"{d}/steps_to_goal.npy")
    goal = np.load(f"{d}/goal_positions.npy")
    obst = np.load(f"{d}/obstacle_positions.npy")
    T = cmds.shape[1]
    if episode_len is None:
        episode_len = T
    early_cut = episode_len - 10
    rows = []
    for i in range(traj.shape[0]):
        t = traj[i]; g = goal[i]; ob = obst[i]
        lm = _last_move_step(t)
        end = t[lm]; start = t[0]
        init_dist = float(np.linalg.norm(start - g))
        final_dist = float(np.linalg.norm(end - g))
        min_goal = float(np.linalg.norm(t[:lm + 1] - g, axis=1).min())
        success = (stg[i] < episode_len) or (min_goal <= GOAL_R + 1e-3)
        min_obs_end = float(np.linalg.norm(ob - end, axis=1).min())
        collided = (not success) and (lm < early_cut) and (min_obs_end < coll_dist + COLL_MARGIN)
        oc = "success" if success else ("collision" if collided else "timeout")
        c = cmds[i, :max(lm, 1)]
        vx, vy, vyaw = c[:, 0], c[:, 1], c[:, 2]
        path_len = float(np.linalg.norm(np.diff(t[:lm + 1], axis=0), axis=1).sum())
        straight = max(init_dist, 1e-6)
        sgn = np.sign(vyaw)
        signchg = float(np.mean(np.abs(np.diff(sgn)) > 0)) if len(vyaw) > 1 else 0.0
        w = min(300, lm)
        stall = float(np.linalg.norm(t[lm] - t[max(lm - w, 0)])) if lm > 0 else 0.0
        rows.append(dict(outcome=oc, init_dist=init_dist, final_dist=final_dist,
                         circuitousness=path_len / straight,
                         frac_closed=(init_dist - final_dist) / straight,
                         vx_mean=float(vx.mean()), vy_absmean=float(np.abs(vy).mean()),
                         vyaw_absmean=float(np.abs(vyaw).mean()), vyaw_signchg=signchg,
                         nearest_obstacle_at_end=min_obs_end, stall_disp_last300=stall,
                         last_move_step=lm))
    cc = Counter(r["outcome"] for r in rows)
    keys = ["circuitousness", "frac_closed", "vx_mean", "vy_absmean", "vyaw_absmean",
            "vyaw_signchg", "nearest_obstacle_at_end", "stall_disp_last300",
            "last_move_step", "init_dist", "final_dist"]
    per_class = {}
    for oc in ["success", "collision", "timeout"]:
        sub = [r for r in rows if r["outcome"] == oc]
        per_class[oc] = {"n": len(sub),
                         **{k: (float(np.mean([r[k] for r in sub])) if sub else None) for k in keys}}
    out = {"n_episodes": len(rows), "recon_counts": dict(cc),
           "coll_to_ratio": (cc["collision"] / cc["timeout"]) if cc["timeout"] else None,
           "per_class": per_class}
    mp = f"{d}/metrics.json"
    if os.path.exists(mp):
        m = json.load(open(mp)).get("metrics", {})
        out["metrics_rates"] = {k: m.get(k) for k in
                                ["success_rate", "collision_rate", "timeout_rate", "fall_rate"]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="an intensity_<d> dir (has trajectories.npy) OR a 'density' parent dir")
    ap.add_argument("--density", default=None,
                    help="'all' or a value like 0.16 / 0_16 when --eval-dir is a density parent")
    ap.add_argument("--coll-dist", type=float, default=0.6,
                    help="contact distance = robot_radius + obstacle_radius (default 0.6)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    results = {}
    if os.path.exists(os.path.join(args.eval_dir, "trajectories.npy")):
        results[os.path.basename(args.eval_dir.rstrip("/"))] = analyze_density(args.eval_dir, args.coll_dist)
    else:
        subs = sorted(glob.glob(os.path.join(args.eval_dir, "intensity_*")))
        if args.density and args.density != "all":
            tag = args.density.replace(".", "_")
            subs = [s for s in subs if s.rstrip("/").endswith(tag)]
        for s in subs:
            if os.path.exists(os.path.join(s, "trajectories.npy")):
                results[os.path.basename(s.rstrip("/"))] = analyze_density(s, args.coll_dist)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    for dn, r in results.items():
        print(f"[{dn}] recon={r['recon_counts']} coll:to={r['coll_to_ratio']} "
              f"metrics={r.get('metrics_rates')}")
        for oc in ["collision", "timeout"]:
            pc = r["per_class"][oc]
            if pc["n"]:
                print(f"   {oc:9s} n={pc['n']:3d} vx={pc['vx_mean']:.3f} "
                      f"|vyaw|={pc['vyaw_absmean']:.3f} signchg={pc['vyaw_signchg']:.3f} "
                      f"near_obs={pc['nearest_obstacle_at_end']:.2f} frac_closed={pc['frac_closed']:.2f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
