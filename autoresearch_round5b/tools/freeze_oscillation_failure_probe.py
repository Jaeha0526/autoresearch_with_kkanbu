#!/usr/bin/env python3
"""freeze_oscillation_failure_probe.py

Per-episode FAILURE-MODE classifier for a V5 six-density eval dir: separates the
FREEZE/STALL/OSCILLATE (non-commit / timeout) failure from collide-at-speed, and
splits frozen episodes into open-space vs stuck-on-obstacle.

PURPOSE
  Aggregate collision/timeout rates do not tell you HOW a policy fails. This probe reads
  the raw per-episode arrays and classifies each episode as success / frozen-open /
  frozen-at-obstacle / wandering, and reports the stall + yaw-oscillation signature
  (forward speed and yaw sign-flip rate, success vs failure). Built for offline_rl-B1,
  where high-density failures were dominated by open-space freezing (28% of episodes @0.16)
  with a 6-7x yaw-oscillation gap vs success — the expert-data OOD / §13.6 indecision
  freeze, NOT the online-RL collide-at-speed mode.

CLASSIFICATION (per episode)
  success           : steps_to_goal < episode_length (reached goal)
  failure           : steps_to_goal == episode_length (ran the whole episode)
    frozen          : >--frozen-frac of the last --frozen-window steps are stationary
                      (per-step displacement < --frozen-disp); split by distance to the
                      nearest active obstacle at the final pose (< --near-obst = at-obstacle)
    wandering        : kept moving but never arrived (circling / oscillating)
  Reported per group: stall_frac (|v_fwd|<--stall), frozen_tail, yaw_flip_rate (sign(vyaw)
  flips), mean |vyaw|, mean forward speed, straightness (net/path displacement).

INPUT  (each --eval-dir is a 'density' dir containing intensity_<d>/ with:)
  commands.npy (N,T,3 = vx,vy,vyaw)  trajectories.npy (N,T+1,2)
  obstacle_positions.npy (N,M,2, large-negative padding)  steps_to_goal.npy (N,)

OUTPUT
  Printed per-density table (pooled over all --eval-dir) + per-dir decomposition + JSON.

USAGE
  python freeze_oscillation_failure_probe.py \
      --eval-dir /.../eval/seed_1/density /.../eval/seed_2/density /.../eval/seed_3/density \
      --densities 0_08,0_12,0_16 --output freeze.json

APPLICABLE WHEN
  Explaining a high-density timeout/collision failure split MECHANISTICALLY for ANY paradigm
  whose eval writes the per-intensity .npy episode arrays — does the policy stall/oscillate
  (non-commit) or collide-at-speed? Pass multiple --eval-dir to pool seeds. CPU-only.
"""
import argparse, glob, json, os
import numpy as np


def episode_metrics(cmd, traj, obst, pad, stall, frozen_disp, frozen_window):
    vx, vyaw = cmd[:, 0], cmd[:, 2]
    disp = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    path = float(disp.sum())
    net = float(np.linalg.norm(traj[-1] - traj[0]))
    s = np.sign(vyaw); s[s == 0] = 1
    tail = disp[-frozen_window:] if len(disp) >= frozen_window else disp
    act = obst[(obst[:, 0] > pad) & (obst[:, 1] > pad)]
    min_obst_final = float(np.sqrt(((traj[-1] - act) ** 2).sum(1)).min()) if len(act) else float("nan")
    return dict(
        stall_frac=float(np.mean(np.abs(vx) < stall)),
        frozen_tail=float(np.mean(tail < frozen_disp)),
        yaw_flip_rate=float(np.mean(s[1:] != s[:-1])),
        mean_abs_vyaw=float(np.mean(np.abs(vyaw))),
        mean_fwd=float(np.mean(vx)),
        straight=float(net / (path + 1e-9)),
        min_obst_final=min_obst_final,
    )


def classify_density(eval_dirs, dens, args):
    groups = {"success": [], "frozen_open": [], "frozen_obst": [], "wander": []}
    per_dir = {}
    for ed in eval_dirs:
        base = os.path.join(ed, f"intensity_{dens}")
        if not os.path.isdir(base):
            continue
        cmd = np.load(f"{base}/commands.npy"); traj = np.load(f"{base}/trajectories.npy")
        obst = np.load(f"{base}/obstacle_positions.npy"); stg = np.load(f"{base}/steps_to_goal.npy")
        T = cmd.shape[1]
        counts = dict(success=0, frozen_open=0, frozen_obst=0, wander=0)
        for i in range(cmd.shape[0]):
            m = episode_metrics(cmd[i], traj[i], obst[i], args.obst_pad, args.stall,
                                 args.frozen_disp, args.frozen_window)
            if stg[i] < T:
                g = "success"
            elif m["frozen_tail"] > args.frozen_frac:
                g = ("frozen_obst" if (not np.isnan(m["min_obst_final"]) and m["min_obst_final"] < args.near_obst)
                     else "frozen_open")
            else:
                g = "wander"
            groups[g].append(m); counts[g] += 1
        per_dir[ed] = counts
    return groups, per_dir


def gmean(lst, k):
    vals = [d[k] for d in lst if not (isinstance(d[k], float) and np.isnan(d[k]))]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", nargs="+", required=True, help="one or more 'density' dirs (pooled)")
    ap.add_argument("--densities", default=None, help="comma list e.g. 0_08,0_12,0_16 (default: auto-detect)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--stall", type=float, default=0.1, help="|v_fwd| below this = near-stationary command")
    ap.add_argument("--frozen-disp", type=float, default=1e-3, help="per-step displacement below this = stuck")
    ap.add_argument("--frozen-window", type=int, default=2000, help="trailing steps used for the frozen test")
    ap.add_argument("--frozen-frac", type=float, default=0.5, help="frac of window stuck to call episode frozen")
    ap.add_argument("--near-obst", type=float, default=0.6, help="final dist-to-obstacle below this = at-obstacle")
    ap.add_argument("--obst-pad", type=float, default=-100.0, help="obstacle padding sentinel (values > this are real)")
    args = ap.parse_args()

    if args.densities:
        dens_list = args.densities.split(",")
    else:
        found = set()
        for ed in args.eval_dir:
            for p in glob.glob(os.path.join(ed, "intensity_*")):
                found.add(os.path.basename(p).replace("intensity_", ""))
        dens_list = sorted(found)

    out = {"eval_dirs": args.eval_dir, "params": vars(args), "densities": {}}
    print(f"{'dens':>6} {'group':>12} {'n':>4} {'pct':>6} {'stall%':>7} {'frzTail%':>8} "
          f"{'yawFlip%':>8} {'fwd':>6} {'|vyaw|':>7} {'straight':>8} {'minObstEnd':>10}")
    for dens in dens_list:
        groups, per_dir = classify_density(args.eval_dir, dens, args)
        total = sum(len(v) for v in groups.values())
        drec = {"total": total, "per_dir": per_dir, "groups": {}}
        for g, lst in groups.items():
            pct = 100 * len(lst) / total if total else 0.0
            rec = dict(n=len(lst), pct=pct,
                       stall=100 * gmean(lst, "stall_frac"), frozen_tail=100 * gmean(lst, "frozen_tail"),
                       yaw_flip=100 * gmean(lst, "yaw_flip_rate"), fwd=gmean(lst, "mean_fwd"),
                       abs_vyaw=gmean(lst, "mean_abs_vyaw"), straight=gmean(lst, "straight"),
                       min_obst_final=gmean(lst, "min_obst_final"))
            drec["groups"][g] = rec
            print(f"{dens:>6} {g:>12} {len(lst):>4} {pct:>6.1f} {rec['stall']:>7.1f} {rec['frozen_tail']:>8.1f} "
                  f"{rec['yaw_flip']:>8.1f} {rec['fwd']:>6.2f} {rec['abs_vyaw']:>7.3f} {rec['straight']:>8.3f} "
                  f"{rec['min_obst_final']:>10.3f}")
        frozen_pct = drec["groups"]["frozen_open"]["pct"] + drec["groups"]["frozen_obst"]["pct"]
        drec["frozen_total_pct"] = frozen_pct
        print(f"{dens:>6} {'[frozen tot]':>12} {'':>4} {frozen_pct:>6.1f}")
        out["densities"][dens] = drec
        print()
    json.dump(out, open(args.output, "w"), indent=2)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
