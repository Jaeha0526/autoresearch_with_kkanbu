"""command_variance_vs_mean_discriminator.py

Is a short-range command anomaly in the VARIANCE or the MEAN?  A paradigm-agnostic
discriminator for any velocity-command navigation policy under any tuning knob.

For a policy's saved eval rollouts it bins, by SURFACE clearance to the nearest obstacle
(center-distance minus robot+obstacle radii), the per-step commanded-vx MEAN, STD (variance
proxy), forward-driving fraction (vx>0), and lag-1 autocorrelation (computed over consecutive
same-episode same-bin step pairs — a within-trajectory smoothness/jitter measure). It contrasts
a high-density (OOD) band against an in-distribution band so the two competing readings of a
short-range braking anomaly can be told apart:

  NOISE-LEAK reading      : vx-STD SPIKES and lag-1 autocorr DROPS in the near-contact bin
                            relative to mid-range AND relative to the in-distribution band
                            => exploration noise surviving into the deployed (greedy/det-eval)
                            rollout; the corrective lever is the SAMPLING temperature.
  DETERMINISTIC-MEAN read : vx-STD stays FLAT across clearance bins but the MEAN vx moves
                            (e.g. releases toward contact) => the trained mean policy shifted;
                            the corrective lever must target the MEAN, not the sampling.

Eval is normally deterministic (mean action), so step-to-step vx variance reflects the deployed
policy's response spread, NOT Gaussian action sampling — lag-1 autocorr is the jitter measure.

Input  : a density-sweep eval dir (the standard V5 main.py-evaluate bundle). --eval-dir may point
         either at a single sweep dir containing intensity_<DEN>/ cells, or at a parent containing
         seed_<S>/density/intensity_<DEN>/ (use --seeds to aggregate). Each cell needs
         commands/trajectories/obstacle_positions .npy ; commands[...,0] = vx.
Output : JSON (per-seed/per-density/per-bin stats + the 3-seed-mean near-vs-mid contrast) + a
         printed table. Optional plot of vx mean/std vs clearance.

Usage:
  python command_variance_vs_mean_discriminator.py --eval-dir <.../eval> --seeds 1,2,3 \
      --densities 0.04,0.12,0.16 --output varmean.json [--plot varmean.png] \
      [--robot-radius 0.3] [--obstacle-radius 0.3]
  (single-arm: point --eval-dir at one .../seed_N/density and omit --seeds)

Applicable when: BEFORE committing to a mechanism for any velocity-policy tuning A/B
(entropy, LR, clip, reward weight, core-MLP, ...), to decide whether a short-range anomaly is a
sampling-noise leak or a deterministic-mean shift. Not redundant with
command_responsiveness_probe.py (||Δcmd|| slope vs distance — a different question).
Promoted from pure_rl-B1 (reanalysis_turn_2.py, kkanbu-directed).
"""
import argparse
import json
import os

import numpy as np

BINS = [0.0, 1.0, 1.5, 2.0, 3.0]
LBL = ["<1.0", "1.0-1.5", "1.5-2.0", "2.0-3.0"]
MOVE_EPS = 1e-3


def _den_tag(d):
    return str(d).replace(".", "_")


def _resolve_cell(base, seed, den):
    tag = _den_tag(den)
    cands = []
    if seed is not None:
        cands += [os.path.join(base, f"seed_{seed}", "density", f"intensity_{tag}"),
                  os.path.join(base, f"seed_{seed}", f"intensity_{tag}")]
    cands += [os.path.join(base, "density", f"intensity_{tag}"),
              os.path.join(base, f"intensity_{tag}")]
    for c in cands:
        if os.path.isdir(c):
            return c
    return None


def load_cell(d):
    return (np.load(os.path.join(d, "commands.npy")),
            np.load(os.path.join(d, "trajectories.npy")),
            np.load(os.path.join(d, "obstacle_positions.npy")))


def per_bin(cmd, traj, obst, robot_r, obst_r):
    E, T, _ = cmd.shape
    bin_vx = [[] for _ in LBL]
    bin_pairs = [[] for _ in LBL]
    for e in range(E):
        mv = np.linalg.norm(np.diff(traj[e, :T + 1, :2], axis=0), axis=1)
        live = np.where(mv > MOVE_EPS)[0]
        last = live[-1] + 1 if len(live) else T
        ob = obst[e]
        ob = ob[np.abs(ob).max(1) < 900]
        if len(ob) == 0 or last < 2:
            continue
        p = traj[e, :last, :2]
        vx = cmd[e, :last, 0]
        clr = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2).min(1) - robot_r - obst_r
        bidx = np.digitize(clr, BINS) - 1
        for i in range(len(LBL)):
            m = bidx == i
            if m.any():
                bin_vx[i].append(vx[m])
        for t in range(len(vx) - 1):
            b = bidx[t]
            if 0 <= b < len(LBL) and bidx[t + 1] == b:
                bin_pairs[b].append((vx[t], vx[t + 1]))
    return bin_vx, bin_pairs


def summarize(bin_vx, bin_pairs):
    out = []
    for i, lbl in enumerate(LBL):
        vx = np.concatenate(bin_vx[i]) if bin_vx[i] else np.array([])
        pairs = np.array(bin_pairs[i]) if bin_pairs[i] else np.zeros((0, 2))
        if len(pairs) > 5 and pairs[:, 0].std() > 1e-6 and pairs[:, 1].std() > 1e-6:
            ac = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
        else:
            ac = float("nan")
        out.append({
            "bin": lbl, "n": int(len(vx)),
            "vx_mean": float(vx.mean()) if len(vx) else float("nan"),
            "vx_std": float(vx.std()) if len(vx) else float("nan"),
            "vx_fwd_frac": float((vx > 0).mean()) if len(vx) else float("nan"),
            "lag1_autocorr": ac, "n_pairs": int(len(pairs)),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="density-sweep dir, or a parent with seed_<S>/density/ (use --seeds)")
    ap.add_argument("--seeds", default="",
                    help="comma seeds to aggregate (e.g. 1,2,3); omit for single-dir mode")
    ap.add_argument("--densities", default="0.04,0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] or [None]
    dens = [d.strip() for d in a.densities.split(",") if d.strip()]
    res = {}
    for seed in seeds:
        key = f"seed_{seed}" if seed is not None else "single"
        res[key] = {}
        for den in dens:
            cell = _resolve_cell(a.eval_dir, seed, den)
            if cell is None:
                res[key][den] = None
                continue
            bv, bp = per_bin(*load_cell(cell), a.robot_radius, a.obstacle_radius)
            res[key][den] = summarize(bv, bp)

    for key in res:
        print(f"\n===== {key} =====")
        print(f"{'den':6} {'bin':9} {'n':>7} {'vx_mean':>8} {'vx_std':>7} {'fwd%':>6} {'lag1AC':>7}")
        for den in dens:
            if res[key][den] is None:
                continue
            for r in res[key][den]:
                print(f"{den:6} {r['bin']:9} {r['n']:7d} {r['vx_mean']:8.3f} {r['vx_std']:7.3f} "
                      f"{100 * r['vx_fwd_frac']:5.1f} {r['lag1_autocorr']:7.3f}")

    # near (<1.0) vs mid (1.5-2.0) contrast, mean over seeds
    print("\n===== mean over seeds: <1.0m vs 1.5-2.0m (std / lag1AC / fwd%) =====")
    print(f"{'den':6} | {'std<1':>6} {'std1.5-2':>9} | {'AC<1':>6} {'AC1.5-2':>8} | {'fwd<1':>6} {'fwd1.5-2':>9}")
    contrast = {}
    for den in dens:
        def col(binlbl, fld):
            vals = [next((r[fld] for r in res[k][den] if r["bin"] == binlbl), float("nan"))
                    for k in res if res[k][den] is not None]
            return float(np.nanmean(vals)) if vals else float("nan")
        contrast[den] = {"std_near": col("<1.0", "vx_std"), "std_mid": col("1.5-2.0", "vx_std"),
                         "ac_near": col("<1.0", "lag1_autocorr"), "ac_mid": col("1.5-2.0", "lag1_autocorr"),
                         "fwd_near": col("<1.0", "vx_fwd_frac"), "fwd_mid": col("1.5-2.0", "vx_fwd_frac")}
        c = contrast[den]
        print(f"{den:6} | {c['std_near']:6.3f} {c['std_mid']:9.3f} | {c['ac_near']:6.3f} "
              f"{c['ac_mid']:8.3f} | {100 * c['fwd_near']:6.1f} {100 * c['fwd_mid']:9.1f}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6), dpi=100)
        xs = [(BINS[i] + BINS[i + 1]) / 2 for i in range(len(LBL))]
        for den in dens:
            means = [np.nanmean([next((r["vx_mean"] for r in res[k][den] if r["bin"] == LBL[i]), np.nan)
                                 for k in res if res[k][den] is not None]) for i in range(len(LBL))]
            stds = [np.nanmean([next((r["vx_std"] for r in res[k][den] if r["bin"] == LBL[i]), np.nan)
                                for k in res if res[k][den] is not None]) for i in range(len(LBL))]
            ax1.plot(xs, means, "-o", label=f"δ{den}")
            ax2.plot(xs, stds, "-o", label=f"δ{den}")
        ax1.set_title("mean commanded vx by clearance"); ax1.set_xlabel("surface clearance (m)")
        ax1.set_ylabel("mean vx"); ax1.legend()
        ax2.set_title("vx STD by clearance"); ax2.set_xlabel("surface clearance (m)")
        ax2.set_ylabel("vx std"); ax2.legend()
        fig.tight_layout(); fig.savefig(a.plot); print(f"plot -> {a.plot}")

    with open(a.output, "w") as f:
        json.dump({"per_arm": res, "near_vs_mid": contrast}, f, indent=2)
    print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
