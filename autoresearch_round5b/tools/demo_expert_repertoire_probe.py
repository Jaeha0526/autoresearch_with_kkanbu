"""Expert-demo action-repertoire probe for BC/PIL streams.

Purpose
-------
A BC/PIL student can only reproduce behaviors that exist in its TARGETS. When a
control student fails on OOD (e.g. drives into obstacles with no braking/strafing),
the decisive question is whether the missing evasive primitive is absent from the
EXPERT DEMOS — in which case no input-side regularizer (obs-noise) and no pure-BC
hyperparameter can manufacture it. This tool samples the demo hdf5 and reports:
  - the expert action distribution (vx/vy/vyaw): means, |.| percentiles, idle/brake
    fractions (lateral-channel-dead? speed clutter-invariant?);
  - whether the expert RESPONDS to local clutter: actions binned by per-frame closest
    LIDAR beam (proximity), plus proximity-action correlations;
  - the LIDAR signal scale vs a candidate obs-noise sigma (is an input-noise knob
    even large enough to register, or is the problem the targets?).

Input
-----
--demo    : path to the demo hdf5 (datasets `observations` [N, >=66] and
            `actions` [N, 3] = vx,vy,vyaw; V5 layout: obs[:, :2] base,
            obs[:, 2:66] = 64 LIDAR beams).
--num-samples : random frames to sample (default 200000).
--lidar-slice : "2:66" obs index range for the LIDAR beams (default).
--noise-sigma : candidate obs-noise std to contextualize against LIDAR scale (default 0.05).
--seed    : RNG seed (default 0).
--output  : JSON path for the summary.

Output
------
JSON {actions: {...}, lidar: {...}, clutter_response: [...], correlations: {...}} +
printed tables. CPU-only, seconds (reads only the sampled rows via h5py fancy index).

Applicable when
---------------
Explaining a BC/PIL student's behavioral ceiling or an inert input-side tuning knob:
test whether the behavior the knob was meant to induce is present in the expert
targets at all. Generalizes to any demo hdf5 with `observations`+`actions`. If your
LIDAR convention differs (inverse-coded: large=near), the clutter bins are reported
for BOTH the min-beam and max-beam axis so the responder direction is visible either
way.
"""
import argparse, json
import numpy as np
import h5py


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--num-samples", type=int, default=200_000)
    ap.add_argument("--lidar-slice", default="2:66")
    ap.add_argument("--noise-sigma", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.lidar_slice.split(":"))
    rng = np.random.default_rng(args.seed)
    with h5py.File(args.demo, "r") as f:
        N = f["actions"].shape[0]
        n = min(args.num_samples, N)
        idx = np.sort(rng.choice(N, size=n, replace=False))
        acts = f["actions"][idx]
        obs = f["observations"][idx, :hi]
    lidar = obs[:, lo:hi]
    vx, vy, vyaw = acts[:, 0], acts[:, 1], acts[:, 2]
    sig = args.noise_sigma

    out = {"n": int(n), "actions": {}, "lidar": {}, "clutter_response": {}, "correlations": {}}
    print(f"=== EXPERT ACTION DISTRIBUTION (n={n}) ===")
    for name, a in [("vx", vx), ("vy", vy), ("vyaw", vyaw)]:
        p = np.percentile(np.abs(a), [50, 90, 95, 99])
        out["actions"][name] = {"mean": float(a.mean()), "std": float(a.std()),
                                "abs_p50": float(p[0]), "abs_p90": float(p[1]),
                                "abs_p95": float(p[2]), "abs_p99": float(p[3]),
                                "min": float(a.min()), "max": float(a.max())}
        print(f"{name:>5}: mean {a.mean():+.4f} std {a.std():.4f} |.|p50/90/95/99="
              f"{p[0]:.4f}/{p[1]:.4f}/{p[2]:.4f}/{p[3]:.4f} min {a.min():+.3f} max {a.max():+.3f}")
    out["actions"]["frac_vy_idle"] = float((np.abs(vy) < 0.02).mean())
    out["actions"]["frac_vx_slow"] = float((vx < 0.30).mean())
    out["actions"]["frac_vx_stop"] = float((vx < 0.10).mean())
    print(f"frac |vy|<0.02 (lateral idle): {out['actions']['frac_vy_idle']*100:.1f}% | "
          f"vx<0.30: {out['actions']['frac_vx_slow']*100:.1f}% | vx<0.10: {out['actions']['frac_vx_stop']*100:.1f}%")

    permin = lidar.min(1); permax = lidar.max(1)
    out["lidar"] = {"min": float(lidar.min()), "max": float(lidar.max()),
                    "mean": float(lidar.mean()), "std": float(lidar.std()),
                    "closest_beam_std": float(permin.std()),
                    "noise_sigma": sig,
                    "sigma_over_closest_std": float(sig / (permin.std() + 1e-9))}
    print(f"\n=== LIDAR scale vs noise sigma={sig} ===")
    print(f"beams [{lidar.min():.3f},{lidar.max():.3f}] std {lidar.std():.3f}; "
          f"closest-beam std {permin.std():.3f}; sigma/closest_std={out['lidar']['sigma_over_closest_std']:.2f}")

    print("\n=== CLUTTER RESPONSE (action vs proximity quintile) ===")
    for label, prox in [("min_beam", permin), ("max_beam", permax)]:
        qs = np.quantile(prox, [0, .2, .4, .6, .8, 1.0])
        rows = []
        print(f" binned by {label}: {'bin':>16} {'n':>7} {'vx':>8} {'|vy|':>8} {'vyaw_var':>9}")
        for b in range(5):
            l, h = qs[b], qs[b + 1]
            m = (prox >= l) & (prox <= h if b == 4 else prox < h)
            if m.sum() == 0:
                continue
            r = {"lo": float(l), "hi": float(h), "n": int(m.sum()),
                 "vx": float(vx[m].mean()), "abs_vy": float(np.abs(vy[m]).mean()),
                 "vyaw_var": float(vyaw[m].var())}
            rows.append(r)
            print(f"  [{l:6.3f},{h:6.3f}] {m.sum():7d} {r['vx']:8.3f} {r['abs_vy']:8.4f} {r['vyaw_var']:9.4f}")
        out["clutter_response"][label] = rows

    def safecorr(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])
    out["correlations"] = {"closest_vx": safecorr(permin, vx),
                           "closest_absvy": safecorr(permin, np.abs(vy)),
                           "closest_absvyaw": safecorr(permin, np.abs(vyaw))}
    print(f"\ncorr(closest-beam, vx)={out['correlations']['closest_vx']} "
          f"|vy|={out['correlations']['closest_absvy']} |vyaw|={out['correlations']['closest_absvyaw']}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
