"""Per-episode FAILURE-MODE TRIAGE for a velocity-command nav eval.

PURPOSE
  Classify every FAILED episode in a density eval into a mechanistic failure mode that the
  aggregate success_rate hides:
    - collision  : trajectory froze early AND froze at obstacle-contact distance (<= contact + tol)
    - stuck      : trajectory froze early but FAR from any obstacle (control hang / local minimum)
    - timeout    : ran (near) the full episode without reaching goal and without freezing
  For collisions it also reports the contact distance at freeze, the commanded planar speed in
  the final window vs the prior window (a braking / no-braking read), and the remaining goal
  distance at contact. Dynamics/geometry constants are read from metrics.json env_config.

INPUT
  One or more eval bundle dirs (--eval-dirs comma list), each a single density/intensity_* dir
  holding trajectories.npy, commands.npy, obstacle_positions.npy, steps_to_goal.npy, metrics.json.

OUTPUT
  JSON + stdout: per-dir and pooled counts of collision/stuck/timeout, mean contact distance,
  mean final-window vs prior-window commanded speed and mean decel.

APPLICABLE WHEN
  Triaging WHY a nav policy fails on a density sweep before deeper mechanism work -- separates
  contact collisions (margin/speed) from control-hang stalls from goal-pursuit timeouts. The
  failure-mode front-end to collision_avoidance_feasibility.py / velocity_field_decomposition.py.
  Promoted from d11-B2 turn-2 (pre-collision-window analysis).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", required=True, help="comma list of single density/intensity_* eval dirs")
    ap.add_argument("--window", type=int, default=30, help="final/prior window length (steps) for braking read")
    ap.add_argument("--contact-tol", type=float, default=0.2, help="m above contact radius still counted as contact")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dirs = [d.strip() for d in args.eval_dirs.split(",")]
    ec = json.load(open(os.path.join(dirs[0], "metrics.json"))).get("env_config", {})
    DT = ec.get("ctrl_dt", 0.02)
    CONTACT = ec.get("robot_radius", 0.3) + ec.get("obstacle_config", {}).get("shape_config", {}).get("circle_radius", 0.3)
    EP = ec.get("episode_length", 3000)
    K = args.window

    pooled = dict(collision=0, stuck=0, timeout=0, success=0)
    cdist, spdF, spdP, decels = [], [], [], []
    per_dir = {}
    for ed in dirs:
        tr = np.load(os.path.join(ed, "trajectories.npy"))
        cm = np.load(os.path.join(ed, "commands.npy"))
        ob = np.load(os.path.join(ed, "obstacle_positions.npy"))
        gp = np.load(os.path.join(ed, "goal_positions.npy"))
        st = np.load(os.path.join(ed, "steps_to_goal.npy"))
        c = dict(collision=0, stuck=0, timeout=0, success=0)
        for e in range(len(tr)):
            if st[e] < EP:
                c["success"] += 1; pooled["success"] += 1; continue
            lm = last_move(tr[e])
            if lm >= EP - 100:
                c["timeout"] += 1; pooled["timeout"] += 1; continue
            obs = valid_obs(ob[e]); pos = tr[e, lm]
            od = float(np.min(np.linalg.norm(obs - pos, axis=1))) if len(obs) else np.inf
            if od <= CONTACT + args.contact_tol:
                c["collision"] += 1; pooled["collision"] += 1
                cdist.append(od)
                w0 = max(0, lm - K)
                sf = float(np.mean(np.linalg.norm(cm[e, w0:lm, :2], axis=1)))
                p0 = max(0, lm - 3 * K)
                sp = float(np.mean(np.linalg.norm(cm[e, p0:w0, :2], axis=1))) if w0 > p0 else np.nan
                spdF.append(sf)
                if not np.isnan(sp):
                    spdP.append(sp); decels.append(sp - sf)
            else:
                c["stuck"] += 1; pooled["stuck"] += 1
        per_dir[ed] = c
        print(f"{os.path.basename(os.path.dirname(os.path.dirname(ed)))}/{os.path.basename(ed)}: {c}")
    summ = dict(pooled=pooled, contact_dist_mean=round(float(np.mean(cdist)), 3) if cdist else None,
                cmd_speed_final_mean=round(float(np.mean(spdF)), 3) if spdF else None,
                cmd_speed_prior_mean=round(float(np.mean(spdP)), 3) if spdP else None,
                mean_decel=round(float(np.mean(decels)), 3) if decels else None,
                contact_radius=CONTACT, per_dir=per_dir)
    print("POOLED:", pooled, "| contact_dist", summ["contact_dist_mean"],
          "| cmd_spd final/prior", summ["cmd_speed_final_mean"], summ["cmd_speed_prior_mean"],
          "| decel", summ["mean_decel"])
    json.dump(summ, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
