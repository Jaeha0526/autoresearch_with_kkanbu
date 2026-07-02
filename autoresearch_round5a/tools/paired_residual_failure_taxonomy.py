#!/usr/bin/env python3
"""paired_residual_failure_taxonomy.py

Localizes WHERE a matched-layout intervention's residual failure lives, separating three
distinct mechanisms that all look like "still collides" in aggregate:

  (1) NON-ENGAGEMENT (gate/head silent): residual collision is at the SAME obstacle the
      baseline hit, and the arm's clearance delta at that obstacle ~ 0  -> the intervention
      did not act here.
  (2) MAGNITUDE / MARGIN CEILING: same obstacle, clearance delta POSITIVE but sub-threshold
      (smaller than the flip-set's typical gain) -> it acted but not enough.
  (3) WRONG-DIRECTION / DISPLACED-CONFLICT (myopia): arm CLEARED the baseline's obstacle but
      hit a DIFFERENT neighbor -> a local fix that created a new conflict.

Also splits CHURN (baseline-clean -> arm-collides) into "tipped a baseline NEAR-MISS" vs
"steered into a FRESH obstacle baseline passed far from", and runs a "room existed" corridor
test (gap from the colliding obstacle to its nearest neighbor; > 2*contact => a passable
corridor existed, so the residual is NOT a packed-space dead-end).

Interpreting (1) vs (2) vs (3) tells you the next lever: (1)->widen engagement/supervision,
(2)->increase intervention authority, (3)->add multi-obstacle awareness. (1)/(2)/(3) with a
passable corridor distinguishes a fixable steering/engagement limit from a true
physics/coverage wall.

INPUT/OUTPUT: same matched-layout paired convention as paired_flip_correction_geometry.py.

Applicable when: a collision-dominated matched-layout A/B helps overall but leaves a
residual, and you must say WHY the residual survives (and hence what to fix next). Pairs
with collision_reaction_geometry_by_density.py (single-arm reactivity) and
collision_geolocation_paired_contrast.py (paired relocation).

Usage:
  python autoresearch_round5a/tools/paired_residual_failure_taxonomy.py \
    --arm-a-eval <intervention_eval_dir> --arm-b-eval <baseline_eval_dir> \
    --densities 0.12,0.16 --output residual_taxonomy.json \
    [--contact-dist 0.6] [--goal-radius 0.5] [--obs-radius 0.3] [--room-half 14.9] \
    [--corridor-mult 2.0] [--near-miss 1.0]
"""
import argparse, json, os
import numpy as np


def _load(eval_root, tag):
    p = os.path.join(eval_root, "density", f"intensity_{tag}")
    return (np.load(p + "/trajectories.npy"),
            np.load(p + "/obstacle_positions.npy"), np.load(p + "/goal_positions.npy"))


def _valid(o, room_half):
    m = (np.abs(o[:, 0]) < room_half) & (np.abs(o[:, 1]) < room_half)
    return o[m]


def _epath(t):
    d = np.linalg.norm(np.diff(t, axis=0), axis=1)
    mv = np.where(d > 1e-4)[0]
    return t[:(mv[-1] + 2) if len(mv) else 1]


def _offender(path, obs):
    dd = np.linalg.norm(path[:, None, :] - obs[None, :, :], axis=2)
    t, k = np.unravel_index(dd.argmin(), dd.shape)
    return int(k), float(dd[t, k])


def analyze(a_root, b_root, tag, args):
    ta, oa, ga = _load(a_root, tag)
    tb, ob, gb = _load(b_root, tag)
    if not (np.allclose(oa, ob) and np.allclose(ga, gb)):
        raise SystemExit(f"[FATAL] layouts not matched at density {tag}")
    N = ta.shape[0]
    same_delta, diff_cleared_base, churn_nearmiss, churn_fresh = [], 0, 0, 0
    n_same = n_diff = n_churn = 0
    corridor = []
    for e in range(N):
        obs = _valid(oa[e], args.room_half)
        pa = _epath(ta[e]); pb = _epath(tb[e])
        ka, da = _offender(pa, obs); kb, db = _offender(pb, obs)
        coll_a = da < args.contact_dist; coll_b = db < args.contact_dist
        if coll_a and coll_b:
            if ka == kb:
                n_same += 1
                oc = obs[kb]
                same_delta.append(float(np.linalg.norm(pa - oc, axis=1).min() - np.linalg.norm(pb - oc, axis=1).min()))
                others = np.delete(obs, kb, axis=0)
                gap = float(np.linalg.norm(others - oc, axis=1).min()) if len(others) else 99.0
                corridor.append(gap)
            else:
                n_diff += 1
                ocb = obs[kb]
                diff_cleared_base += int(np.linalg.norm(pa - ocb, axis=1).min() > args.contact_dist)
        elif coll_a and not coll_b:
            n_churn += 1
            oca = obs[ka]
            base_min = np.linalg.norm(pb - oca, axis=1).min()
            if base_min < args.near_miss:
                churn_nearmiss += 1
            else:
                churn_fresh += 1
    out = dict(density=tag, n_residual=n_same + n_diff, n_same_obstacle=n_same, n_different_obstacle=n_diff,
               n_churn=n_churn)
    if same_delta:
        sd = np.array(same_delta)
        out.update(same_clearance_delta_mean=float(sd.mean()), same_clearance_delta_median=float(np.median(sd)),
                   same_clearance_delta_frac_pos=float((sd > 0).mean()))
    if corridor:
        c = np.array(corridor)
        out.update(corridor_gap_median=float(np.median(c)),
                   corridor_frac_passable=float((c > args.corridor_mult * args.contact_dist).mean()))
    out.update(different_arm_cleared_baseline_obs=diff_cleared_base,
               churn_tipped_near_miss=churn_nearmiss, churn_steered_into_fresh=churn_fresh)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True)
    ap.add_argument("--arm-b-eval", required=True)
    ap.add_argument("--densities", default="0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--contact-dist", type=float, default=0.6)
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--obs-radius", type=float, default=0.3)
    ap.add_argument("--room-half", type=float, default=14.9)
    ap.add_argument("--corridor-mult", type=float, default=2.0)
    ap.add_argument("--near-miss", type=float, default=1.0)
    args = ap.parse_args()
    tags = [d.strip().replace(".", "_") for d in args.densities.split(",")]
    results = {t: analyze(args.arm_a_eval, args.arm_b_eval, t, args) for t in tags}
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
