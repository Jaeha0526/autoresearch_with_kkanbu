#!/usr/bin/env python3
"""multiseed_composite_aggregator.py

Universal multi-seed aggregation for a V5 density-sweep experiment.

For an eval bundle laid out as
    <eval-dir>/seed_<S>/density/intensity_<DEN>/metrics.json
this computes, paradigm-agnostically:
  * per-seed composite scores (density-weighted success, canonical weights/denom),
  * the N-seed mean + stratified percentile-bootstrap 95% CI on the composite,
  * per-density 3(/N)-seed mean + bootstrap 95% CI,
  * Delta of the composite vs a paradigm-anchor bar and vs a tuned bar
    (with CI separation flags), and
  * an optional falsification-clause check: "do the named bands each rise by
    >= THRESH over their per-band anchor values?"

Promoted from d10-B1 scratchpad/agg_3seed.py (kkanbu-directed, register turn).
The d10-specific paths/anchors are now CLI parameters.

INPUT  (CLI):
  --eval-dir     base dir containing seed_<S>/density/intensity_<DEN>/metrics.json
  --seeds        comma list of seed ids            (default 1,2,3)
  --densities    comma list of intensity tokens    (default 0_01,0_02,0_04,0_08,0_12,0_16)
  --weights      comma list, one per density       (default 1,1,1,1.5,2,2.5)
  --denom        composite denominator             (default sum(weights) if omitted)
  --anchor-bar   paradigm-anchor composite to test CI-separation against (optional)
  --tuned-bar    tuned-candidate composite to test CI-separation against (optional)
  --anchor-bands comma list of per-band anchor success % (for falsification, optional)
  --falsify-bands comma list of density tokens that must each rise >= --falsify-thresh
  --falsify-thresh  per-band rise threshold in pp   (default 4.0)
  --n-resamples  bootstrap resamples                (default 1000)
  --output       path to write JSON summary

OUTPUT: prints a table + writes a JSON dict with per-seed composites, composite
mean/CI, per-density mean/CI/std, deltas vs bars, and falsification verdict.
"""
import argparse, json, os
import numpy as np
import scipy.stats as ss


def _boot(arr, n_resamples, seed=12345):
    arr = np.asarray(arr, float)
    if len(arr) < 2:
        v = float(arr.mean()) if len(arr) else float("nan")
        return v, v, v
    res = ss.bootstrap((arr,), np.mean, n_resamples=n_resamples,
                       method="percentile", random_state=seed)
    return float(arr.mean()), float(res.confidence_interval.low), float(res.confidence_interval.high)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--densities", default="0_01,0_02,0_04,0_08,0_12,0_16")
    ap.add_argument("--weights", default="1,1,1,1.5,2,2.5")
    ap.add_argument("--denom", type=float, default=None)
    ap.add_argument("--anchor-bar", type=float, default=None)
    ap.add_argument("--tuned-bar", type=float, default=None)
    ap.add_argument("--anchor-bands", default=None)
    ap.add_argument("--falsify-bands", default=None)
    ap.add_argument("--falsify-thresh", type=float, default=4.0)
    ap.add_argument("--n-resamples", type=int, default=1000)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    seeds = [s.strip() for s in a.seeds.split(",") if s.strip()]
    dens = [d.strip() for d in a.densities.split(",") if d.strip()]
    weights = [float(w) for w in a.weights.split(",")]
    assert len(weights) == len(dens), "weights must match densities"
    wmap = dict(zip(dens, weights))
    denom = a.denom if a.denom is not None else sum(weights)

    # success rate (percent) per seed per density
    SR = {}
    for s in seeds:
        SR[s] = {}
        for d in dens:
            mp = os.path.join(a.eval_dir, f"seed_{s}", "density", f"intensity_{d}", "metrics.json")
            m = json.load(open(mp))
            x = m.get("metrics", m)
            SR[s][d] = x["success_rate"] * 100.0

    comp = {s: sum(wmap[d] * SR[s][d] for d in dens) / denom for s in seeds}
    cvals = np.array([comp[s] for s in seeds])
    cm, clo, chi = _boot(cvals, a.n_resamples)

    out = {"seeds": seeds, "densities": dens, "weights": weights, "denom": denom,
           "per_seed_composite": {s: round(comp[s], 3) for s in seeds},
           "composite_mean": round(cm, 3), "composite_ci": [round(clo, 3), round(chi, 3)],
           "composite_std": round(float(cvals.std(ddof=1)) if len(cvals) > 1 else 0.0, 3),
           "per_density": {}, "deltas": {}, "falsification": None}

    print("Per-seed composites:", {s: round(comp[s], 2) for s in seeds})
    print(f"Composite mean={cm:.2f}  95%CI=[{clo:.2f},{chi:.2f}]  std={out['composite_std']}")

    anchor_bands = None
    if a.anchor_bands:
        ab = [float(v) for v in a.anchor_bands.split(",")]
        assert len(ab) == len(dens)
        anchor_bands = dict(zip(dens, ab))

    print("\nPer-density mean +- bootstrap CI:")
    for d in dens:
        vals = np.array([SR[s][d] for s in seeds])
        mn, lo, hi = _boot(vals, a.n_resamples)
        rec = {"mean": round(mn, 2), "ci": [round(lo, 2), round(hi, 2)],
               "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2),
               "per_seed": [round(float(v), 1) for v in vals]}
        if anchor_bands is not None:
            rec["delta_vs_anchor_band"] = round(mn - anchor_bands[d], 2)
        out["per_density"][d] = rec
        extra = f"  Δband={rec.get('delta_vs_anchor_band'):+.1f}" if anchor_bands else ""
        print(f"  d={d:<5} mean={mn:6.1f}  CI=[{lo:5.1f},{hi:5.1f}]  std={rec['std']:.1f}{extra}")

    for name, bar in (("anchor_bar", a.anchor_bar), ("tuned_bar", a.tuned_bar)):
        if bar is not None:
            sep = clo > bar or chi < bar
            out["deltas"][name] = {"bar": bar, "delta": round(cm - bar, 2),
                                   "delta_ci": [round(clo - bar, 2), round(chi - bar, 2)],
                                   "ci_separated": bool(sep),
                                   "direction": "above" if cm > bar else "below"}
            print(f"vs {name} {bar}: Δ={cm-bar:+.2f} CI=[{clo-bar:+.2f},{chi-bar:+.2f}] separated={sep}")

    if a.falsify_bands and anchor_bands is not None:
        fb = [d.strip() for d in a.falsify_bands.split(",")]
        checks = {}
        all_pass = True
        for d in fb:
            mn = out["per_density"][d]["mean"]
            rise = mn - anchor_bands[d]
            ok = rise >= a.falsify_thresh
            all_pass = all_pass and ok
            checks[d] = {"rise": round(rise, 2), "pass": bool(ok)}
        out["falsification"] = {"threshold": a.falsify_thresh, "bands": checks,
                                "all_bands_rose": bool(all_pass),
                                "clause_triggered": bool(not all_pass)}
        print(f"\nFalsification (each of {fb} must rise >= {a.falsify_thresh}pp): "
              f"{'NOT triggered (all rose)' if all_pass else 'TRIGGERED'}")
        for d, c in checks.items():
            print(f"  {d}: rise {c['rise']:+.1f}  {'PASS' if c['pass'] else 'FAIL'}")

    json.dump(out, open(a.output, "w"), indent=2)
    print(f"\nWrote {a.output}")


if __name__ == "__main__":
    main()
