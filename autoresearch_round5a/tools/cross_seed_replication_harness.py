#!/usr/bin/env python3
"""cross_seed_replication_harness.py

Checks whether a matched-layout paired MECHANISM signal replicates across training seeds —
a separate, broadly reusable concern from any single mechanism probe. Given several per-seed
eval roots for the intervention arm and ONE matched baseline eval root, it recomputes, per
seed, two robust paired signals at each density:
  - FLIP clearance gain (collision->no-collision episodes): mean + frac>0, and
  - SAME-obstacle RESIDUAL clearance delta: mean + frac>0,
so you can see at a glance whether the WIN mechanism (positive flip gain) and the RESIDUAL
mechanism (near-zero residual delta = non-engagement) are seed-robust or a single-seed
artifact.

A mechanism that holds frac>0 ~= 1.0 on flips across every seed and ~0 residual delta across
every seed is a real, reportable mechanism; one that swings sign by seed is noise.

INPUT  : --arm-seed-evals = comma-separated list of per-seed eval roots (intervention);
         --baseline-eval   = the single matched baseline eval root.
OUTPUT : --output JSON, per seed per density.

Applicable when: confirming any paired geometric mechanism signal is seed-robust before
writing it into a card (R5a §4.4 requires 3-seed confirmation for non-cratered results).

Usage:
  python autoresearch_round5a/tools/cross_seed_replication_harness.py \
    --arm-seed-evals <s1_dir>,<s2_dir>,<s3_dir> --baseline-eval <baseline_dir> \
    --densities 0.16 --output replication.json \
    [--contact-dist 0.6] [--goal-radius 0.5] [--room-half 14.9]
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


def per_seed(arm_root, base_root, tag, args):
    ta, oa, ga = _load(arm_root, tag)
    tb, ob, gb = _load(base_root, tag)
    if not (np.allclose(oa, ob) and np.allclose(ga, gb)):
        raise SystemExit(f"[FATAL] layouts not matched at density {tag}")
    N = ta.shape[0]
    flip, resid = [], []
    for e in range(N):
        obs = _valid(oa[e], args.room_half)
        pa = _epath(ta[e]); pb = _epath(tb[e])
        ka, da = _offender(pa, obs); kb, db = _offender(pb, obs)
        coll_a = da < args.contact_dist; coll_b = db < args.contact_dist
        oc = obs[kb]
        if coll_b and not coll_a:
            flip.append(float(np.linalg.norm(pa - oc, axis=1).min() - np.linalg.norm(pb - oc, axis=1).min()))
        if coll_a and coll_b and ka == kb:
            resid.append(float(np.linalg.norm(pa - oc, axis=1).min() - np.linalg.norm(pb - oc, axis=1).min()))
    fg = np.array(flip); rd = np.array(resid)
    out = dict(density=tag, n_flip=len(fg), n_same_residual=len(rd))
    if len(fg):
        out.update(flip_gain_mean=float(fg.mean()), flip_gain_frac_pos=float((fg > 0).mean()))
    if len(rd):
        out.update(residual_delta_mean=float(rd.mean()), residual_delta_frac_pos=float((rd > 0).mean()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-seed-evals", required=True, help="comma-separated per-seed intervention eval roots")
    ap.add_argument("--baseline-eval", required=True, help="single matched baseline eval root")
    ap.add_argument("--densities", default="0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--contact-dist", type=float, default=0.6)
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--room-half", type=float, default=14.9)
    args = ap.parse_args()
    seed_dirs = [s.strip() for s in args.arm_seed_evals.split(",")]
    tags = [d.strip().replace(".", "_") for d in args.densities.split(",")]
    results = {}
    for sd in seed_dirs:
        name = os.path.basename(sd.rstrip("/")) or sd
        results[name] = {t: per_seed(sd, args.baseline_eval, t, args) for t in tags}
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
