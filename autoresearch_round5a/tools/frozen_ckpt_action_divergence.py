#!/usr/bin/env python3
"""frozen_ckpt_action_divergence.py — eval-time A/B action-divergence probe.

For two eval-config arms run on the SAME frozen checkpoint (deterministic flags on,
so identical scenarios per seed), measure how much a knob actually moves the policy
*action*, not just the verdict. Two stages:

  Stage 1 (cheap precondition): per-density DIVERGENCE RATE = fraction of frames
          where the two arms' velocity commands differ (> --tol).
  Stage 2 (load-bearing): on the divergent frames, the ANGLE |Δθ| between the two
          (vx,vy) steering vectors and the steering-magnitude ratio. This separates
          "the knob changed the action's DIRECTION" from "cosmetically nudged it".

A knob with a high divergence rate but |Δθ|≈0 is COSMETIC (e.g. a pure-pursuit
lookahead shrink over near-collinear waypoints) — it cannot change outcomes.

Input  : --eval-dir holding per-config subdirs, each with
         <config>/density/intensity_<d>/commands.npy  shape (E, T, 3) = (vx,vy,vyaw).
         (Falls back to episode_data/*.npz 'commands' if commands.npy absent.)
Output : --output JSON with per-density divergence rate + |Δθ|/ratio percentiles.

Usage:
  python frozen_ckpt_action_divergence.py --eval-dir <root> \
      --arm-a static_lo5 --arm-b gated_cg1.0 --output div.json [--tol 1e-6]

Applicable when: any eval-time A/B of two configs on one frozen policy (gating,
action scaling, lookahead, obs-mask) where you must know if the knob moves the
action's direction before trusting an outcome verdict.
"""
import argparse, glob, json, os
import numpy as np


def _load_commands(arm_dir, dens):
    p = f"{arm_dir}/density/{dens}/commands.npy"
    if os.path.exists(p):
        return np.load(p)
    npzs = sorted(glob.glob(f"{arm_dir}/density/{dens}/episode_data/*.npz"))
    if not npzs:
        return None
    return np.stack([np.load(z)["commands"] for z in npzs])


def _densities(arm_dir):
    return sorted(os.path.basename(p) for p in glob.glob(f"{arm_dir}/density/intensity_*"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="root holding per-config arm subdirs")
    ap.add_argument("--arm-a", required=True, help="baseline config subdir name")
    ap.add_argument("--arm-b", required=True, help="candidate config subdir name")
    ap.add_argument("--output", required=True)
    ap.add_argument("--tol", type=float, default=1e-6, help="command-diff threshold for a 'divergent' frame")
    args = ap.parse_args()

    a_dir = os.path.join(args.eval_dir, args.arm_a)
    b_dir = os.path.join(args.eval_dir, args.arm_b)
    out = {"arm_a": args.arm_a, "arm_b": args.arm_b, "tol": args.tol, "per_density": {}}
    pooled_dth = []
    for dens in _densities(a_dir):
        A = _load_commands(a_dir, dens)
        B = _load_commands(b_dir, dens)
        if A is None or B is None:
            continue
        n = min(A.shape[1], B.shape[1]); e = min(A.shape[0], B.shape[0])
        A = A[:e, :n]; B = B[:e, :n]
        diff = np.abs(A - B).max(-1)
        fire = diff > args.tol
        av, bv = A[..., :2], B[..., :2]
        amag = np.linalg.norm(av, axis=-1); bmag = np.linalg.norm(bv, axis=-1)
        cos = (av * bv).sum(-1) / np.maximum(amag * bmag, 1e-9)
        dth = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        dxy = np.linalg.norm(av - bv, axis=-1)
        ff = fire
        rec = {"divergence_rate_pct": float(100 * fire.mean()),
               "n_divergent": int(fire.sum())}
        if fire.sum():
            df = dth[ff]
            rec.update({
                "dtheta_deg_p50": float(np.median(df)),
                "dtheta_deg_p90": float(np.percentile(df, 90)),
                "dtheta_deg_p99": float(np.percentile(df, 99)),
                "frac_dtheta_lt5deg": float((df < 5).mean()),
                "frac_dtheta_gt30deg": float((df > 30).mean()),
                "abs_dxy_p50": float(np.median(dxy[ff])),
                "frac_abs_dxy_gt0p1": float((dxy[ff] > 0.1).mean()),
                "mag_ratio_p50": float(np.median(bmag[ff] / np.maximum(amag[ff], 1e-9))),
            })
            pooled_dth.append(df)
        out["per_density"][dens] = rec
    if pooled_dth:
        pd = np.concatenate(pooled_dth)
        out["pooled"] = {"frac_dtheta_lt5deg": float((pd < 5).mean()),
                         "frac_dtheta_gt30deg": float((pd > 30).mean()),
                         "verdict_hint": "COSMETIC" if (pd < 5).mean() > 0.9 else "MOVES_ACTION"}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
