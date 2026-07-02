#!/usr/bin/env python3
"""Collision geolocation + paired identical-scenario two-arm contrast.

Confound-closer for any two-arm density-sweep A/B where eval scenarios are SHARED
by episode index (same obstacle field + start + goal per episode across arms — the
standard V5 fixed-seed eval). Two generic primitives:

  1. Geometric collision reclassification (robust to NON-terminal-collision envs,
     where a collided episode still runs to the full horizon and has
     steps_to_goal == episode_length, so an "early-termination" classifier finds
     zero collisions). A non-success episode is a COLLISION if the robot centre
     comes within --contact-dist (robot_r + obstacle_r) of any obstacle; impact =
     first contact step. Success = final robot xy within --goal-radius of goal.

  2. Paired identical-scenario contrast: for every scenario where ARM-B collides,
     report ARM-A's outcome on the byte-identical field/start/goal. If arm-A
     succeeds on many of the scenarios arm-B crashes, the geometry is not the
     cause — the representation/recipe difference is. Also geolocates the hit
     obstacle's nearest-rank in arm-B's K-step approach (was the obstacle it hit
     in its nearest slot, i.e. "had the information").

Per-density layout expected under each --arm-*-eval dir:
  density/intensity_<D_with_underscore>/{trajectories,obstacle_positions,steps_to_goal,goal_positions}.npy
(a few alternate layouts are auto-detected).

Input:  --arm-a-eval <dir> --arm-b-eval <dir> --arm-a-name A --arm-b-name B
        --densities 0.12,0.16
Output: --output <out.json>

Origin: promoted from d07-B1 mechanism analysis (reanalysis_turn_2.py); the
KNN-specific rank-swap machinery was intentionally NOT promoted.
"""
import argparse, glob, json, os
import numpy as np

PAD_DEFAULT = -1000.0


def _density_dir(eval_dir, d):
    tag = f"{d:.2f}".replace(".", "_")
    for c in [os.path.join(eval_dir, "density", f"intensity_{tag}"),
              os.path.join(eval_dir, f"intensity_{tag}"),
              os.path.join(eval_dir, f"density_{d:.2f}"),
              os.path.join(eval_dir, f"d_{d:.2f}")]:
        if os.path.isdir(c):
            return c
    hits = [h for h in glob.glob(os.path.join(eval_dir, "**", f"*{tag}*"), recursive=True)
            if os.path.isdir(h) and os.path.exists(os.path.join(h, "trajectories.npy"))]
    if hits:
        return hits[0]
    raise FileNotFoundError(f"no eval dir for density {d} under {eval_dir}")


def _load(ddir):
    return (np.load(os.path.join(ddir, "trajectories.npy")),
            np.load(os.path.join(ddir, "obstacle_positions.npy")),
            np.load(os.path.join(ddir, "steps_to_goal.npy")),
            np.load(os.path.join(ddir, "goal_positions.npy")))


def _classify(traj, obs, stg, goal, contact, goal_r, pad):
    """Return dict episode-> (label, impact_step). label in success/collision/timeout."""
    out = {}
    for e in range(traj.shape[0]):
        term = int(min(stg[e], traj.shape[1] - 1))
        v = obs[e][~np.all(obs[e] == pad, axis=1)]
        path = traj[e, :term + 1]
        if np.linalg.norm(path[-1] - goal[e]) <= goal_r:
            out[e] = ("success", -1); continue
        if v.shape[0] == 0:
            out[e] = ("timeout", -1); continue
        mind = np.min(np.linalg.norm(path[:, None, :] - v[None, :, :], axis=2), axis=1)
        hit = np.where(mind < contact)[0]
        out[e] = ("collision", int(hit[0])) if hit.size else ("timeout", -1)
    return out


def _geoloc_rank(traj, obs, cls, K, band, topk, pad):
    """For each arm-B collision, in the K-step approach what fraction of steps had the
    hit obstacle ranked slot-1 / within top-k by distance."""
    t1, tk = [], []
    for e, (lab, imp) in cls.items():
        if lab != "collision":
            continue
        v = obs[e][~np.all(obs[e] == pad, axis=1)]
        if v.shape[0] < 2:
            continue
        path = traj[e]
        hitobj = int(np.argmin(np.linalg.norm(v - path[imp], axis=1)))
        c1 = ck = ns = 0
        for t in range(max(1, imp - K), imp + 1):
            d = np.linalg.norm(v - path[t], axis=1)
            order = [i for i in np.argsort(d)[:topk] if d[i] < band]
            ns += 1
            if order and order[0] == hitobj:
                c1 += 1
            if hitobj in order:
                ck += 1
        if ns:
            t1.append(c1 / ns); tk.append(ck / ns)
    return (float(np.mean(t1)) if t1 else float("nan"),
            float(np.mean(tk)) if tk else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True)
    ap.add_argument("--arm-b-eval", required=True)
    ap.add_argument("--arm-a-name", default="A")
    ap.add_argument("--arm-b-name", default="B")
    ap.add_argument("--densities", default="0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--contact-dist", type=float, default=0.65, help="robot_r + obstacle_r + margin (m)")
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--approach-steps", type=int, default=25)
    ap.add_argument("--band", type=float, default=3.85)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--pad", type=float, default=PAD_DEFAULT)
    args = ap.parse_args()

    densities = [float(x) for x in args.densities.split(",")]
    res = {"arm_a": args.arm_a_name, "arm_b": args.arm_b_name, "by_density": {}}
    for d in densities:
        tA, oA, sA, gA = _load(_density_dir(args.arm_a_eval, d))
        tB, oB, sB, gB = _load(_density_dir(args.arm_b_eval, d))
        cA = _classify(tA, oA, sA, gA, args.contact_dist, args.goal_radius, args.pad)
        cB = _classify(tB, oB, sB, gB, args.contact_dist, args.goal_radius, args.pad)
        bcoll = [e for e, (l, _) in cB.items() if l == "collision"]
        paired = {"arm_a_success": sum(1 for e in bcoll if cA.get(e, ("", 0))[0] == "success"),
                  "arm_a_collision": sum(1 for e in bcoll if cA.get(e, ("", 0))[0] == "collision"),
                  "arm_a_timeout": sum(1 for e in bcoll if cA.get(e, ("", 0))[0] == "timeout")}
        t1, tk = _geoloc_rank(tB, oB, cB, args.approach_steps, args.band, args.topk, args.pad)
        res["by_density"][f"{d:.2f}"] = {
            "arm_b_collisions": len(bcoll),
            "paired_arm_a_outcome_on_same_scenarios": paired,
            "arm_b_hit_obstacle_in_slot1_frac": t1,
            "arm_b_hit_obstacle_in_topk_frac": tk,
            "arm_b_counts": {k: sum(1 for _, (l, _) in cB.items() if l == k) for k in ("success", "collision", "timeout")},
            "arm_a_counts": {k: sum(1 for _, (l, _) in cA.items() if l == k) for k in ("success", "collision", "timeout")},
        }
    json.dump(res, open(args.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
