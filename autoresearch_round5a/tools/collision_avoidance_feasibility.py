"""Kinematic COLLISION-AVOIDANCE FEASIBILITY test for a velocity-command nav policy.

PURPOSE
  For a collision-dominated failure tail, decide the mechanistic binary:
    - irreducible PHYSICS WALL   : at contact, NO admissible command (full brake / max-rate
                                   sidestep) issued at detection could have avoided contact.
    - UNEXPLOITED SPEED-CONTROL LEVER : a feasible avoidance command existed but the policy
                                   kept driving into contact (it never learned brake-for-clearance).
  Dynamics (achievable deceleration, strafe speed) are estimated EMPIRICALLY from the closed-loop
  trajectory derivative -- no retraining, no dynamics model assumed beyond a point-mass surrogate.

INPUT
  One or more eval bundle dirs (comma list via --eval-dirs), each a single density/intensity_*
  dir holding trajectories.npy, commands.npy, obstacle_positions.npy, steps_to_goal.npy, metrics.json.
  Geometry/dynamics constants (ctrl_dt, robot_radius, obstacle radius, lidar range, max strafe)
  are read from metrics.json env_config; CLI flags override.

OUTPUT
  JSON + stdout: empirical realized-speed and achievable-deceleration percentiles; and, per tested
  detection gap d_det, the fraction of contact collisions that were brake-feasible / sidestep-feasible
  / any-admissible-avoidance-feasible, plus the overall VERDICT.

APPLICABLE WHEN
  ANY collision-dominated nav failure tail (any paradigm) where you must distinguish 'the policy
  physically could not avoid this' from 'the policy left a control lever (forward-speed modulation)
  on the table'. The mechanistic complement to avoidance_alignment_probe.py (which asks if the
  steering DIRECTION is right) -- this asks if ANY admissible command existed. Promoted from d11-B2 turn-3.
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


def load_cfg(eval_dir, args):
    cfg = {}
    mj = os.path.join(eval_dir, "metrics.json")
    if os.path.exists(mj):
        ec = json.load(open(mj)).get("env_config", {})
        cfg["ctrl_dt"] = ec.get("ctrl_dt", 0.02)
        cfg["robot_r"] = ec.get("robot_radius", 0.3)
        cfg["obs_r"] = ec.get("obstacle_config", {}).get("shape_config", {}).get("circle_radius", 0.3)
        cfg["lidar"] = ec.get("lidar_config", {}).get("max_range", 10.0)
        cfg["strafe_max"] = ec.get("command_config", {}).get("max_velocity", [1.5, 0.8, 1.2])[1]
        cfg["ep_len"] = ec.get("episode_length", 3000)
    cfg.setdefault("ctrl_dt", 0.02); cfg.setdefault("robot_r", 0.3); cfg.setdefault("obs_r", 0.3)
    cfg.setdefault("lidar", 10.0); cfg.setdefault("strafe_max", 0.8); cfg.setdefault("ep_len", 3000)
    if args.ctrl_dt: cfg["ctrl_dt"] = args.ctrl_dt
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", required=True, help="comma list of single density/intensity_* eval dirs (multi-seed ok)")
    ap.add_argument("--detect-gaps", default="1,2,3,5", help="comma list of detection gaps (m) to test")
    ap.add_argument("--lat-clearance", type=float, default=0.3, help="lateral displacement (m) needed to clear")
    ap.add_argument("--ctrl-dt", type=float, default=None, dest="ctrl_dt", help="override ctrl_dt (s)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dirs = [d.strip() for d in args.eval_dirs.split(",")]
    gaps = [float(x) for x in args.detect_gaps.split(",")]
    cfg = load_cfg(dirs[0], args)
    DT, RR, OR = cfg["ctrl_dt"], cfg["robot_r"], cfg["obs_r"]
    CONTACT = RR + OR

    # empirical dynamics
    realized, decel = [], []
    coll_records = []  # (traj, gap_to_contact_series, contacted_target)
    for ed in dirs:
        tr = np.load(os.path.join(ed, "trajectories.npy"))
        st = np.load(os.path.join(ed, "steps_to_goal.npy"))
        ob = np.load(os.path.join(ed, "obstacle_positions.npy"))
        for e in range(len(tr)):
            T = last_move(tr[e])
            if T >= 50:
                v = np.linalg.norm(np.diff(tr[e, :T + 1], axis=0), axis=1) / DT
                realized.append(v); decel.append(-np.diff(v) / DT)
        for e in np.where(st >= cfg["ep_len"])[0]:
            lm = last_move(tr[e])
            if lm >= cfg["ep_len"] - 100:
                continue  # timeout, not a contact collision
            obs = valid_obs(ob[e])
            if len(obs) == 0:
                continue
            pos = tr[e, lm]
            tgt = obs[np.argmin(np.linalg.norm(obs - pos, axis=1))]
            if np.linalg.norm(pos - tgt) > 1.0:
                continue  # stuck far from any obstacle, not a contact collision
            gap_ser = np.linalg.norm(tr[e, :lm + 1] - tgt, axis=1) - CONTACT
            coll_records.append((tr[e], gap_ser))

    realized = np.concatenate(realized); decel = np.concatenate(decel)
    a99, a999 = float(np.percentile(decel, 99)), float(np.percentile(decel, 99.9))
    res = dict(env=cfg, n_collisions=len(coll_records),
               realized_speed=dict(p50=float(np.median(realized)), p90=float(np.percentile(realized, 90)),
                                   max=float(realized.max())),
               achievable_decel=dict(p99=a99, p999=a999, max=float(decel.max())), feasibility={})
    print(f"n_contact_collisions={len(coll_records)}  realized_speed p90={np.percentile(realized,90):.2f}  "
          f"decel p99={a99:.2f} p99.9={a999:.2f} m/s^2  contact_radius={CONTACT}")
    for alab, a in [("a99", a99), ("a999", a999)]:
        res["feasibility"][alab] = {}
        for d_det in gaps:
            nb = nl = na = nt = 0
            for traj, gap_ser in coll_records:
                idx = np.where(gap_ser <= d_det)[0]
                if len(idx) == 0 or idx[0] < 2:
                    continue
                i0 = idx[0]; gap = gap_ser[i0]
                if gap <= 0:
                    continue
                v = np.linalg.norm(traj[i0] - traj[i0 - 1]) / DT
                nt += 1
                brake_ok = (v * v / (2 * a)) <= gap
                t_avail = gap / max(v, 1e-3)
                lat_ok = cfg["strafe_max"] * t_avail >= args.lat_clearance
                nb += brake_ok; nl += lat_ok; na += (brake_ok or lat_ok)
            if nt:
                res["feasibility"][alab][f"d_det_{d_det:g}m"] = dict(
                    n=nt, brake_feasible_pct=round(100 * nb / nt, 1),
                    sidestep_feasible_pct=round(100 * nl / nt, 1),
                    any_avoidance_pct=round(100 * na / nt, 1))
                print(f"  [{alab}] d_det={d_det:g}m n={nt} brake={100*nb/nt:.0f}% sidestep={100*nl/nt:.0f}% any={100*na/nt:.0f}%")
    any99 = [v["any_avoidance_pct"] for v in res["feasibility"]["a99"].values()]
    res["verdict"] = ("UNEXPLOITED_SPEED_CONTROL_LEVER" if any99 and min(any99) >= 90
                      else "PHYSICS_WALL" if any99 and max(any99) <= 10 else "MIXED")
    print("VERDICT:", res["verdict"])
    json.dump(res, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
