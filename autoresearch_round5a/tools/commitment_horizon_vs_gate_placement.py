#!/usr/bin/env python3
"""commitment_horizon_vs_gate_placement.py

Is a gated reactive-braking reward term placed DOWNSTREAM of the point of no return
(inert by construction), or upstream where it could still change the outcome?

For a collision-dominated navigation density-sweep eval bundle (V5 main.py-evaluate
layout: trajectories.npy + obstacle_positions.npy per intensity dir), this reconstructs
each contact collision from robot/obstacle geometry and computes, for an assumed sustained
deceleration `a`, the COMMITMENT HORIZON of each collision: the surface clearance at which
stopping first becomes kinematically infeasible (stop_need = v^2/(2a) > remaining clearance).
It then compares that horizon to a candidate reward-gate radius `--gate` and reports:
  - the commitment-clearance distribution (the point-of-no-return radius);
  - the fraction of collisions ALREADY committed by the time the gate fires (clearance < gate);
  - the fraction whose commitment horizon lies OUTSIDE (>) the gate — i.e. the gate is
    downstream of the decision point, so a gate-local reward term is inert by construction;
  - speed at gate-entry and the stop distance it implies vs what the gate offers.

Sweep several `--decels` (e.g. an external/sibling sustained figure AND an optimistic peak)
to bound the horizon. The forward-pointing number is the commitment clearance: a real
intervention (e.g. an approach-speed prior) must move UPSTREAM of it. First used on
privileged_rl-B2 (δ0.16): at a=1.64 m/s^2 the commitment clearance was ~0.47m but the reward
gate fired at 0.30m, so 84% of collisions were already committed at gate-entry (inert gate).

Complement to `collision_commitment_probe.py` (committed-vs-recoverable geometry at a single
moment of interest); this reframes it as a kinematic-feasibility horizon swept against d_gate,
generalizing to the whole class of "gated reactive-braking reward term" proposals.

Input:  one or more intensity dirs (e.g. .../seed_N/.../density/intensity_0_16), each with
        trajectories.npy (E,T+1,2) and obstacle_positions.npy (E,Nobs,2).
Output: JSON with per-decel commitment-horizon + gate-placement stats.

Usage:
  python commitment_horizon_vs_gate_placement.py \
    --eval-dirs '.../seed_1/.../intensity_0_16,.../seed_2/.../intensity_0_16' \
    --gate 0.30 --decels 1.64,3.10 --output commit.json
    [--ctrl-dt 0.02] [--robot-radius 0.3] [--obstacle-radius 0.3]
"""
import argparse, json, os
import numpy as np


def _surface_clearance(traj, obst, r_contact):
    ob = obst[np.isfinite(obst).all(axis=1)]
    if ob.shape[0] == 0:
        return None
    d = np.linalg.norm(traj[:, None, :] - ob[None, :, :], axis=2)
    return d.min(axis=1) - r_contact


def collect_collisions(dirs, ctrl_dt, r_contact, contact_eps):
    """Return list of (speed_trace[:c], clearance_trace[:c]) per reconstructed collision."""
    out = []
    for d in dirs:
        traj = np.load(os.path.join(d, "trajectories.npy"))
        obst = np.load(os.path.join(d, "obstacle_positions.npy"))
        for e in range(traj.shape[0]):
            p = traj[e]
            vel = np.diff(p, axis=0) / ctrl_dt
            spd = np.linalg.norm(vel, axis=1)
            clr = _surface_clearance(p, obst[e], r_contact)
            if clr is None:
                continue
            ci = np.where(clr[: len(spd)] < contact_eps)[0]
            if len(ci) == 0 or ci[0] < 10:
                continue
            c = ci[0]
            out.append((spd[:c], clr[:c]))
    return out


def horizon_for_decel(collisions, a, gate):
    commit_clr, committed_at_gate, spd_gate, commit_gt_gate = [], [], [], []
    for spd, clr in collisions:
        stop_need = spd ** 2 / (2 * a)
        recoverable = stop_need <= clr
        unrec = np.where(~recoverable)[0]
        if len(unrec) > 0:
            fu = unrec[0]
            commit_clr.append(float(clr[fu]))
            commit_gt_gate.append(bool(clr[fu] > gate))
        ge = np.where(clr < gate)[0]
        if len(ge) > 0:
            g = ge[0]
            spd_gate.append(float(spd[g]))
            committed_at_gate.append(bool(stop_need[g] > clr[g]))
    commit_clr = np.array(commit_clr)
    res = {"assumed_decel": a, "gate": gate, "n_collisions": len(collisions),
           "commitment_clearance_m": {
               "median": float(np.median(commit_clr)) if len(commit_clr) else None,
               "mean": float(np.mean(commit_clr)) if len(commit_clr) else None,
               "p90": float(np.percentile(commit_clr, 90)) if len(commit_clr) else None},
           "frac_committed_at_gate_entry": float(np.mean(committed_at_gate)) if committed_at_gate else None,
           "frac_commitment_outside_gate": float(np.mean(commit_gt_gate)) if commit_gt_gate else None,
           "speed_at_gate_entry_median": float(np.median(spd_gate)) if spd_gate else None}
    if spd_gate:
        v = float(np.median(spd_gate))
        res["stop_distance_at_gate_entry_m"] = v ** 2 / (2 * a)
        res["gate_offers_m"] = gate
        res["gate_inert_by_construction"] = (res["frac_committed_at_gate_entry"] or 0) >= 0.5
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", required=True, help="comma-separated intensity dirs (one per seed)")
    ap.add_argument("--eval-dir", default=None, help="alias: single intensity dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--gate", type=float, default=0.30, help="candidate reward-gate surface-clearance radius")
    ap.add_argument("--decels", default="1.64,3.10", help="comma-separated assumed sustained decels (m/s^2)")
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--contact-eps", type=float, default=0.02)
    a = ap.parse_args()

    dirs = [a.eval_dir] if a.eval_dir else [x for x in a.eval_dirs.split(",") if x]
    r_contact = a.robot_radius + a.obstacle_radius
    collisions = collect_collisions(dirs, a.ctrl_dt, r_contact, a.contact_eps)
    decels = [float(x) for x in a.decels.split(",") if x]
    out = {"params": vars(a), "n_collisions": len(collisions),
           "by_decel": [horizon_for_decel(collisions, d, a.gate) for d in decels]}
    with open(a.output, "w") as f:
        json.dump(out, f, indent=2)
    for r in out["by_decel"]:
        print(f"a={r['assumed_decel']} gate={r['gate']}: commit_clr_med={r['commitment_clearance_m']['median']} "
              f"frac_committed_at_gate={r['frac_committed_at_gate_entry']} "
              f"inert_by_construction={r.get('gate_inert_by_construction')}")
    print(f"wrote {a.output}  (n_collisions={len(collisions)})")


if __name__ == "__main__":
    main()
