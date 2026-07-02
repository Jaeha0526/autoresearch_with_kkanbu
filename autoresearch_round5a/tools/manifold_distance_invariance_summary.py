#!/usr/bin/env python3
"""manifold_distance_invariance_summary.py

Post-processor for `matched_state_gain_vs_manifold_distance.py`.

PURPOSE
-------
`matched_state_gain_vs_manifold_distance.py` emits, per arm, a jacobian
partial-derivative gain BINNED by kNN distance to the demo-support manifold
(near -> far / in-distribution -> OOD). Comparing arms by the *overall-mean*
gain magnitude is ambiguous and can point the wrong way (in d09-B5 the WORST
arm had the highest "healthy-looking" self-echo gain magnitude).

This tool re-scores each arm/partial by the DISTANCE-INVARIANCE of the gain
across the near->far bins instead of its magnitude:
  - coefficient of variation (CV = std/|mean|) across bins
  - near-minus-far range (max - min over bins)
  - OLS slope of gain vs. manifold distance (dist_med)
  - near-vs-far endpoint values (first bin, last bin) to expose collapse/inversion

The winning arm's jacobian tends to be FLAT across manifold distance (low CV,
slope ~ 0); a copycat / manifold-parasitic arm's coupling COLLAPSES or INVERTS
in the OOD tail (large |slope|, sign flip). See d09-B5 mechanism analysis:
DART (winner) g_recent flat ~0.13 (slope -0.001); OFF (loser) g_recent
1.22 near-manifold -> -0.32 far-OOD (slope -0.074).

EPISTEMIC STATUS
----------------
This is a HYPOTHESIS DISCRIMINATOR, not a validated selection criterion.
Its job is to surface "invariance vs. magnitude" so you don't select on a
gain that merely rides the training manifold. Distance-invariance as *the*
generalization criterion has NOT yet been replicated across seeds or across a
second OOD axis (kkanbu, d09-B5, 2026-07-02); the epistemic weight of any
single-experiment result stays open until it replicates. Score OOD
generalization by invariance rather than gain magnitude, but do not promote
the CV/slope numbers to a law off one experiment's six bins.

INPUT
-----
--gate-dir : directory containing one or more *.json files produced by
             matched_state_gain_vs_manifold_distance.py. Each JSON must have:
               { "partial": "<i:j>", "n_pool": int,
                 "overall_mean": {ARM: float, ...},
                 "binstats": { "<bin>": {"dist_med": float, "n": int,
                                          ARM: float, ...}, ... } }

OUTPUT
------
--output : optional path to write the per-arm/per-partial invariance table as
           JSON. Always prints a human-readable table to stdout.

USAGE
-----
    python manifold_distance_invariance_summary.py \
        --gate-dir /path/to/eval/mechanism_gate/seed_1 \
        --output   /path/to/invariance_summary.json

APPLICABLE WHEN
---------------
You have a matched-state jacobian (or any per-arm gain) binned by manifold
distance / OOD radius, and you need to score OOD generalization by the
INVARIANCE of the input-output map across the manifold-distance axis rather
than by the magnitude/sign of the gain at any single point.
"""
import argparse
import glob
import json
import os

import numpy as np


def summarize_partial(doc):
    """Return {arm: {stats...}} for one matched_state_gain JSON document."""
    binstats = doc["binstats"]
    bin_keys = sorted(binstats.keys(), key=lambda b: int(b))
    dist = np.array([binstats[b]["dist_med"] for b in bin_keys], dtype=float)
    arms = [k for k in doc["overall_mean"].keys()]
    out = {}
    for arm in arms:
        vals = np.array([binstats[b][arm] for b in bin_keys], dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        cv = std / (abs(mean) + 1e-9)
        rng = float(vals.max() - vals.min())
        slope = float(np.polyfit(dist, vals, 1)[0]) if len(dist) >= 2 else float("nan")
        near = float(vals[0])
        far = float(vals[-1])
        sign_flip = bool(np.sign(near) != np.sign(far) and near != 0.0 and far != 0.0)
        out[arm] = {
            "overall_mean": float(doc["overall_mean"][arm]),
            "bin_values_near_to_far": [float(v) for v in vals],
            "cv_across_bins": cv,
            "range_near_far": rng,
            "slope_gain_per_dist": slope,
            "near_bin": near,
            "far_bin": far,
            "sign_flip_near_to_far": sign_flip,
        }
    return bin_keys, dist, out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-dir", required=True,
                    help="Dir with matched_state_gain_vs_manifold_distance.py *.json outputs")
    ap.add_argument("--output", default=None,
                    help="Optional path to write invariance summary JSON")
    ap.add_argument("--glob", default="*.json",
                    help="Filename glob within --gate-dir (default *.json)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.gate_dir, args.glob)))
    if not files:
        raise SystemExit(f"No JSON files matching {args.glob} in {args.gate_dir}")

    result = {}
    for f in files:
        try:
            doc = json.load(open(f))
            if "binstats" not in doc or "overall_mean" not in doc:
                continue
        except (json.JSONDecodeError, OSError):
            continue
        name = os.path.splitext(os.path.basename(f))[0]
        partial = doc.get("partial", "?")
        bin_keys, dist, stats = summarize_partial(doc)
        result[name] = {"partial": partial, "n_pool": doc.get("n_pool"),
                        "dist_med_bins": [float(d) for d in dist], "arms": stats}

        print(f"\n=== {name} (partial {partial}, n_pool={doc.get('n_pool')}) ===")
        print(f"  manifold-dist bins (near->far): "
              f"{np.array2string(dist, precision=2, floatmode='fixed')}")
        for arm, s in stats.items():
            flip = "  <-- SIGN-FLIP OOD" if s["sign_flip_near_to_far"] else ""
            print(f"  {arm:6s} mean={s['overall_mean']:+.3f} | "
                  f"near={s['near_bin']:+.3f} far={s['far_bin']:+.3f} | "
                  f"CV={s['cv_across_bins']:.2f} range={s['range_near_far']:.3f} "
                  f"slope={s['slope_gain_per_dist']:+.4f}{flip}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        json.dump(result, open(args.output, "w"), indent=2)
        print(f"\n[written] {args.output}")


if __name__ == "__main__":
    main()
