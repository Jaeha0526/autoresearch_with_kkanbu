"""demo_coverage_action_conditional.py

Characterize what maneuvers a demonstrator (BC / PIL / offline-RL) dataset actually
CONTAINS and where its coverage is thin — operationalizing the coverage-vs-competence
distinction so a downstream mechanism story can't conflate the two.

Over a V5 demo HDF5 (observations (N,75), actions (N,3=vx,vy,vyaw)) it computes:
  1. whole-manifold action sanity (esp. whether vy is identically 0 = no lateral DOF);
  2. the JOINT conditional action distribution p(action | nearest-LIDAR-clearance bin
     x heading-error bin) — per bin: occupancy, vx (+ brake fraction), |vyaw| (+ hard-
     turn fraction), vy, and the brake&hard-turn co-occurrence (the escape maneuver);
  3. an ENCLOSURE metric = fraction of the 64-beam LIDAR arc blocked within a radius,
     with tail percentiles — how often the demos ever manufacture a multi-obstacle
     surrounded / pocket configuration (usually near-zero for low-density demos).

Obs layout assumed (V5, 75D): [0:2]=base (d0 goal-dist, d1 heading-err proxy),
  [2:2+num_beams]=LIDAR beams normalized to [0,1] (x max_range = meters), rest=action
  history. Override with --lidar-slice / --num-beams / --max-range / --heading-dim.

OUTPUT: JSON (--output) with the sanity block, the conditional table, and the
  enclosure percentiles + pocket-occupancy fractions.

USAGE:
  python autoresearch_round5a/tools/demo_coverage_action_conditional.py \
      --demo-hdf5 data/imitation/forest/v5_clean.hdf5 --output demo_cov.json --sample 200000

APPLICABLE WHEN: any BC/PIL/offline stream whose tail failure you suspect is a
  demonstrator-coverage or action-distribution issue (e.g. a bimodal escape maneuver,
  a frozen DOF, or a geometry the demos never contain). Reads a fast, representative
  sample (contiguous chunks — scattered fancy-indexing on multi-GB HDF5 is slow).
"""
import argparse, json
import numpy as np
import h5py


def sample_demo(path, n, chunk=5000):
    with h5py.File(path, "r") as f:
        N = f["observations"].shape[0]
        n = min(n, N)
        nchunks = max(1, n // chunk)
        starts = np.linspace(0, max(N - chunk, 0), nchunks).astype(int)
        obs = np.concatenate([f["observations"][s:s + chunk] for s in starts])
        act = np.concatenate([f["actions"][s:s + chunk] for s in starts])
    return obs, act


def _bin_desc(vx, vy, vyaw, mask):
    n = int(mask.sum())
    if n < 20:
        return {"n": n, "note": "too few"}
    a_vx, a_vyaw, a_vy = vx[mask], vyaw[mask], vy[mask]
    return {"n": n, "vx_mean": float(a_vx.mean()), "vx_std": float(a_vx.std()),
            "brake_frac_vx_lt_0.2": float((a_vx < 0.2).mean()),
            "vyaw_absmean": float(np.abs(a_vyaw).mean()),
            "hardturn_frac_abs_gt_0.5": float((np.abs(a_vyaw) > 0.5).mean()),
            "vy_absmean": float(np.abs(a_vy).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-hdf5", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--lidar-slice", default="2:66", help="obs columns for LIDAR block, e.g. 2:66")
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--heading-dim", type=int, default=1, help="obs column used as heading-error proxy")
    ap.add_argument("--enc-radius-m", type=float, default=2.0)
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.lidar_slice.split(":"))
    obs, act = sample_demo(args.demo_hdf5, args.sample)
    lid = obs[:, lo:hi]
    clr_m = lid.min(axis=1) * args.max_range
    absh = np.abs(obs[:, args.heading_dim])
    vx, vy, vyaw = act[:, 0], act[:, 1], act[:, 2]
    enc_thresh_norm = args.enc_radius_m / args.max_range
    enc = (lid < enc_thresh_norm).mean(axis=1)

    out = {"n_sampled": int(obs.shape[0]),
           "sanity": {
               "vy_min": float(vy.min()), "vy_max": float(vy.max()), "vy_std": float(vy.std()),
               "vy_is_frozen_zero": bool(np.allclose(vy, 0.0)),
               "clearance_m_pct_1_5_25_50_90": [float(x) for x in np.percentile(clr_m, [1, 5, 25, 50, 90])],
               "abs_heading_pct_50_90_99": [float(x) for x in np.percentile(absh, [50, 90, 99])]},
           "enclosure": {
               "radius_m": args.enc_radius_m,
               "frac_arc_blocked_pct_50_90_99_99.9": [float(x) for x in np.percentile(enc, [50, 90, 99, 99.9])],
               "max": float(enc.max()),
               "occ_gt_0.30": float((enc > 0.30).mean()),
               "occ_gt_0.40": float((enc > 0.40).mean())},
           "conditional": {}}

    clr_bins = [("clr<1m", clr_m < 1.0), ("1-2m", (clr_m >= 1) & (clr_m < 2)),
                ("2-4m", (clr_m >= 2) & (clr_m < 4)), ("clr>4m", clr_m >= 4)]
    head_bins = [("h_small<0.15", absh < 0.15), ("h_large>0.35", absh > 0.35)]
    for cn, cm in clr_bins:
        for hn, hm in head_bins:
            out["conditional"][f"{cn} & {hn}"] = _bin_desc(vx, vy, vyaw, cm & hm)

    # explicit escape-maneuver co-occurrence in the tight+large-heading bin
    stall = (clr_m >= 0.6) & (clr_m < 1.7) & (absh > 0.35)
    if stall.sum() > 20:
        h, _ = np.histogram(vyaw[stall], bins=[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75])
        out["escape_bin_tight_largeheading"] = {
            "n": int(stall.sum()), "occupancy": float(stall.mean()),
            "brake_and_hardturn_cooccurrence": float(((vx < 0.2) & (np.abs(vyaw) > 0.5))[stall].mean()),
            "vyaw_hist_-.75_-.5_-.25_0_.25_.5_.75": [float(x) for x in (h / h.sum())],
            "bimodal": bool((h / h.sum())[0] > 0.2 and (h / h.sum())[-1] > 0.2)}

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"vy_frozen_zero={out['sanity']['vy_is_frozen_zero']} "
          f"enclosure_max={out['enclosure']['max']:.3f} pocket>0.30_occ={out['enclosure']['occ_gt_0.30']*100:.3f}%")
    eb = out.get("escape_bin_tight_largeheading")
    if eb:
        print(f"escape-bin occ={eb['occupancy']*100:.2f}% brake+hardturn={eb['brake_and_hardturn_cooccurrence']*100:.1f}% "
              f"bimodal={eb['bimodal']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
