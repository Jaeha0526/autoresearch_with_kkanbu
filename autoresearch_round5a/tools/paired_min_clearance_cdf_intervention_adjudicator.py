#!/usr/bin/env python3
"""Paired min-clearance-reached CDF adjudicator for a two-arm frozen-policy / post-hoc-shield A/B.

THE QUESTION IT ANSWERS: does a policy-side intervention (a safety shield, a command post-filter,
a decoding tweak) actually AVOID obstacles, or does it merely RESHAPE HOW the robot hits them?
The answer lives in the outcome variable -- the minimum surface clearance each episode reaches:
  - paired min-clearance CDFs statistically INDISTINGUISHABLE  => intervention is on the wrong
    (avoidance) channel: it changes how hard/where you hit, not WHETHER. Earlier/stronger triggering
    cannot rescue an avoidance failure on a non-avoidance channel.
  - CDFs shift OUTWARD                                          => the intervention buys spatial
    margin (genuine avoidance) -- worth tuning.

Because the two arms differ only by the (frozen-policy) intervention, their eval scenarios are
byte-identical when the evaluator uses a fixed scenario seed, so episodes are PAIRED by (seed, index):
the per-episode min-clearance DIFF and the success saved/lost flip counts are the clean, low-variance
readouts (not just marginal CDFs).

Complements (does NOT duplicate) the existing library:
  - failure_closest_approach_by_outcome.py  -> single-arm closest-approach-to-GOAL by outcome
  - closing_speed_vs_gap_pareto_by_outcome.py -> carried-speed-vs-gap scatter by outcome
  - collision_geolocation_paired_contrast.py -> paired collision reclassification (outcome, not min-clr)
None of them compute the PAIRED per-episode min-clearance distribution + save/lost flips as the
avoid-vs-reshape adjudicator. Pair with realized_impact_speed_at_contact_paired.py for the other half
(if it doesn't avoid, does it at least soften the hit?).

Pure numpy on the standard V5 main.py-evaluate bundle
(trajectories.npy / obstacle_positions.npy / steps_to_goal.npy [+ commands.npy for the runway block]).

Promoted from d11-B4 (reanalysis_turn_2.py, kkanbu-directed register turn) -- there both arms' min-clr
CDFs coincided (d0.16 paired mean shift +0.005m = 1.7% of a robot radius, KS 0.073) => the clean kill
on a forward-speed-cap shield: it changed impact speed, not impact occurrence.
"""
import argparse, json, os
import numpy as np


def resolve_dir(arm_root, seed, den):
    """Support both eval layouts:
      - token layout:  arm_root contains '{seed}'  (e.g. '.../eval/seed_{seed}/gate_0.4')
      - nested layout: arm_root has no token       -> '<arm_root>/seed_<S>'
    then '/density/intensity_<DEN>'."""
    if "{seed}" in arm_root:
        base = arm_root.replace("{seed}", str(seed))
    else:
        base = os.path.join(arm_root, f"seed_{seed}")
    return os.path.join(base, "density", f"intensity_{den}")


def episode_min_clearance(traj, obst, cmd, robot_r, obst_r, move_eps, fire_clr):
    """Per-episode min surface clearance (+ runway/closing-vx if cmd given).
    Truncates the frozen post-termination tail. Drops sentinel-padded obstacles (|coord|>=pad)."""
    pos = traj[1:] if traj.shape[0] == cmd.shape[0] + 1 else traj
    disp = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    mv = np.where(disp > move_eps)[0]
    L = min(int(mv[-1]) + 2 if len(mv) else 1, pos.shape[0])
    p = pos[:L]
    valid = np.all(np.abs(obst) < 50.0, axis=1)
    obs = obst[valid]
    if obs.shape[0] == 0:
        return 99.0, None, None
    clr = np.linalg.norm(p[:, None, :] - obs[None, :, :], axis=2).min(axis=1) - (robot_r + obst_r)
    mn = float(clr.min())
    runway, closing_vx = None, None
    if cmd is not None:
        vx = cmd[:L, 0]
        below = np.where(clr < fire_clr)[0]
        k = int(np.argmin(clr))
        if len(below):
            runway = k - int(below[0])
            w0 = max(0, k - 10)
            closing_vx = float(vx[w0:k + 1].mean()) if k > w0 else float(vx[k])
    return mn, runway, closing_vx


def pctls(x, ps=(5, 10, 25, 50, 75, 90)):
    x = np.asarray(x)
    return {int(p): float(np.percentile(x, p)) for p in ps}


def ks_gap(a, b):
    xs = np.sort(np.concatenate([a, b]))
    sa, sb = np.sort(a), np.sort(b)
    return float(max(abs(np.searchsorted(sa, g, "right") / len(sa)
                        - np.searchsorted(sb, g, "right") / len(sb)) for g in xs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True, help="control/baseline arm root (see resolve_dir; supports '{seed}' token)")
    ap.add_argument("--arm-b-eval", required=True, help="intervention arm root")
    ap.add_argument("--arm-a-name", default="arm_a")
    ap.add_argument("--arm-b-name", default="arm_b")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--densities", default="0_12,0_16", help="intensity tokens, e.g. 0_12,0_16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--fire-clr", type=float, default=0.30, help="clearance (m) used as the runway 'first-fire' threshold")
    ap.add_argument("--contact-band", type=float, default=0.20, help="min-clr below this = collision-band (for runway subset)")
    ap.add_argument("--move-eps", type=float, default=1e-4)
    ap.add_argument("--ep-len", type=int, default=3000)
    args = ap.parse_args()

    seeds = [s.strip() for s in args.seeds.split(",")]
    dens = [d.strip() for d in args.densities.split(",")]
    roots = {args.arm_a_name: args.arm_a_eval, args.arm_b_name: args.arm_b_eval}
    A, B = args.arm_a_name, args.arm_b_name
    out = {"arms": [A, B], "seeds": seeds, "densities": dens, "per_density": {}}

    for den in dens:
        minclr = {A: [], B: []}
        succ = {A: [], B: []}
        runways, closing_vx = [], []
        for seed in seeds:
            per_arm = {}
            for name, root in roots.items():
                d = resolve_dir(root, seed, den)
                tr = np.load(os.path.join(d, "trajectories.npy"))
                ob = np.load(os.path.join(d, "obstacle_positions.npy"))
                stg = np.load(os.path.join(d, "steps_to_goal.npy"))
                cmdp = os.path.join(d, "commands.npy")
                cmd = np.load(cmdp) if os.path.exists(cmdp) else None
                per_arm[name] = (tr, ob, stg, cmd)
            E = per_arm[A][0].shape[0]
            for name in (A, B):
                tr, ob, stg, cmd = per_arm[name]
                for e in range(E):
                    c = cmd[e] if cmd is not None else np.zeros((tr.shape[1] - 1, 3))
                    mn, rw, cv = episode_min_clearance(tr[e], ob[e], c, args.robot_radius,
                                                       args.obstacle_radius, args.move_eps, args.fire_clr)
                    minclr[name].append(mn)
                    s = bool(stg[e] < (args.ep_len - 1))
                    succ[name].append(s)
                    if name == B and (not s) and mn < args.contact_band and rw is not None:
                        runways.append(rw)
                        if cv is not None:
                            closing_vx.append(cv)
        mcA = np.array(minclr[A]); mcB = np.array(minclr[B])
        diff = mcB - mcA
        sA = np.array(succ[A]); sB = np.array(succ[B])
        saved = int(((~sA) & sB).sum()); lost = int((sA & (~sB)).sum())
        rr = args.robot_radius
        block = {
            "n_paired": int(len(mcA)),
            "success_count": {A: int(sA.sum()), B: int(sB.sum())},
            "flips": {"saved_b_over_a": saved, "lost_a_over_b": lost, "net": saved - lost},
            "min_clearance_pctls_m": {A: pctls(mcA), B: pctls(mcB)},
            "paired_diff_m": {"mean": float(diff.mean()), "median": float(np.median(diff)),
                               "std": float(diff.std()),
                               "mean_as_frac_robot_radius": float(abs(diff.mean()) / rr)},
            "paired_diff_fractions": {"b_better_gt5cm": float((diff > 0.05).mean()),
                                       "b_worse_gt5cm": float((diff < -0.05).mean()),
                                       "within_5cm": float((np.abs(diff) <= 0.05).mean())},
            "ks_gap": ks_gap(mcA, mcB),
            "ks_sig_floor_0.05": float(1.36 * np.sqrt(2.0 / len(mcA))),
        }
        if runways:
            rw = np.array(runways)
            block["collision_band_runway"] = {"n": int(len(rw)), "median_steps": float(np.median(rw)),
                                              "mean_steps": float(rw.mean()), "p90_steps": float(np.percentile(rw, 90))}
        if closing_vx:
            cv = np.array(closing_vx)
            block["collision_band_closing_vx"] = {"mean": float(cv.mean()), "median": float(np.median(cv))}
        # verdict hint
        indistinct = block["ks_gap"] < block["ks_sig_floor_0.05"] and abs(diff.mean()) < 0.03
        block["verdict_hint"] = ("WRONG-CHANNEL: min-clearance CDFs indistinguishable -> intervention "
                                 "reshapes the hit, does not avoid it" if indistinct
                                 else "AVOIDANCE-SHIFT: min-clearance moved -> intervention buys spatial margin")
        out["per_density"][den] = block

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    for den, b in out["per_density"].items():
        print(f"[{den}] n={b['n_paired']} succ {b['success_count']} flips {b['flips']} "
              f"| paired_diff mean {b['paired_diff_m']['mean']:+.4f}m "
              f"({b['paired_diff_m']['mean_as_frac_robot_radius']*100:.1f}% robot-radius) "
              f"KS {b['ks_gap']:.3f} vs floor {b['ks_sig_floor_0.05']:.3f} -> {b['verdict_hint']}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
