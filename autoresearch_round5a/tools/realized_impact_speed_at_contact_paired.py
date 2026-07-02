#!/usr/bin/env python3
"""Realized impact-speed-at-contact, paired two-arm — the SOFTENS-vs-AVOIDS stability-channel probe.

Companion to paired_min_clearance_cdf_intervention_adjudicator.py. Once you know an intervention does
NOT avoid the obstacle (min-clearance CDF unchanged), the next question is whether it at least SOFTENS
the hit -- i.e. whether it operates on the STABILITY channel (how hard the contact is, which governs
collision->fall conversion) rather than the AVOIDANCE channel (whether contact happens).

For each CONTACT episode (min surface clearance < --contact-m) it computes the realized robot speed
carried into the closest-approach step (max ||dpos||/dt over a short pre-contact window), for both arms,
and reports the impact-speed distribution + the hard-impact tail (frac > thresholds). If the intervention
pulls the hard-impact tail DOWN it is a stability-preserving softener; if the impact-speed distribution
is unchanged, a 0%-fall / stability-neutral result is a decel-CLAMP guarantee (the shield never commands
an un-absorbable decel), NOT active impact softening.

Pure numpy on the standard V5 evaluate bundle (trajectories.npy / obstacle_positions.npy / steps_to_goal.npy).
Paired by (seed, index) via the same resolve_dir convention as the adjudicator.

Promoted from d11-B4 (reanalysis_turn_3.py, kkanbu-directed register turn): there impact speed was
essentially unchanged (d0.16 mean 1.255->1.223 m/s, p90 flat) -> the 0% fall-rate was a decel-budget-clamp
STABILITY-NEUTRALITY guarantee, not impact softening.
"""
import argparse, json, os
import numpy as np


def resolve_dir(arm_root, seed, den):
    if "{seed}" in arm_root:
        base = arm_root.replace("{seed}", str(seed))
    else:
        base = os.path.join(arm_root, f"seed_{seed}")
    return os.path.join(base, "density", f"intensity_{den}")


def ep_metrics(traj, obst, dt, robot_r, obst_r, move_eps):
    pos = traj[1:] if traj.shape[0] > 1 else traj
    disp = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    mv = np.where(disp > move_eps)[0]
    L = min(int(mv[-1]) + 2 if len(mv) else 1, pos.shape[0])
    p = pos[:L]
    valid = np.all(np.abs(obst) < 50.0, axis=1)
    obs = obst[valid]
    if obs.shape[0] == 0:
        return 99.0, 0.0
    d = np.linalg.norm(p[:, None, :] - obs[None, :, :], axis=2).min(axis=1) - (robot_r + obst_r)
    k = int(np.argmin(d)); mn = float(d[k])
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    w0 = max(0, k - 3); w1 = min(len(sp), k + 1)
    impact = float(sp[w0:w1].max()) if w1 > w0 else 0.0
    return mn, impact


def summ(x, hard):
    x = np.asarray(x)
    if len(x) == 0:
        return {"n": 0}
    o = {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
         "p90": float(np.percentile(x, 90)), "max": float(x.max())}
    for h in hard:
        o[f"frac_gt_{h}"] = float((x > h).mean())
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True, help="control arm root (supports '{seed}' token; else seed_<S> subdir)")
    ap.add_argument("--arm-b-eval", required=True, help="intervention arm root")
    ap.add_argument("--arm-a-name", default="arm_a")
    ap.add_argument("--arm-b-name", default="arm_b")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--densities", default="0_12,0_16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--contact-m", type=float, default=0.05, help="min surface clr below this = contact episode")
    ap.add_argument("--dt", type=float, default=0.02, help="control timestep (s) for realized-speed")
    ap.add_argument("--hard-thresholds", default="0.8,1.0", help="impact-speed (m/s) hard-tail cutoffs")
    ap.add_argument("--move-eps", type=float, default=1e-4)
    args = ap.parse_args()

    seeds = [s.strip() for s in args.seeds.split(",")]
    dens = [d.strip() for d in args.densities.split(",")]
    hard = [float(h) for h in args.hard_thresholds.split(",")]
    roots = {args.arm_a_name: args.arm_a_eval, args.arm_b_name: args.arm_b_eval}
    A, B = args.arm_a_name, args.arm_b_name
    out = {"arms": [A, B], "seeds": seeds, "densities": dens, "per_density": {}}

    for den in dens:
        contact_imp = {A: [], B: []}
        for seed in seeds:
            for name, root in roots.items():
                d = resolve_dir(root, seed, den)
                tr = np.load(os.path.join(d, "trajectories.npy"))
                ob = np.load(os.path.join(d, "obstacle_positions.npy"))
                E = tr.shape[0]
                for e in range(E):
                    mn, imp = ep_metrics(tr[e], ob[e], args.dt, args.robot_radius,
                                         args.obstacle_radius, args.move_eps)
                    if mn < args.contact_m:
                        contact_imp[name].append(imp)
        sA = summ(contact_imp[A], hard); sB = summ(contact_imp[B], hard)
        dmean = (sB.get("mean", 0) - sA.get("mean", 0)) if sA["n"] and sB["n"] else None
        softened = (dmean is not None and dmean < -0.15 and
                    sB.get("p90", 0) < sA.get("p90", 0) - 0.05)
        out["per_density"][den] = {
            A: sA, B: sB, "delta_mean_impact": dmean,
            "verdict_hint": ("SOFTENS: intervention pulls the impact-speed tail down (stability-channel help)"
                             if softened else
                             "NEUTRAL: impact speed ~unchanged -> any 0-fall result is a decel-clamp "
                             "stability-neutrality guarantee, not active softening"),
        }
        print(f"[{den}] {A} {sA} | {B} {sB} | dmean {dmean} -> {out['per_density'][den]['verdict_hint']}")

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
