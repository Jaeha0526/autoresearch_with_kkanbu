"""braking_curve_and_speed_floor_probe.py — commanded-vx braking law + speed-floor artifact control.

For a velocity-command navigation policy's saved eval rollouts (ANY paradigm: pure_rl / privileged_rl /
offline_rl / pil_control), this answers two questions the existing tools do not:

  (1) BRAKING CURVE — does the policy slow down as obstacles get near? Bins mean commanded vx by
      SURFACE clearance to the nearest obstacle (center-distance minus robot+obstacle radii). A reactive
      avoider's vx decays toward close range; a fast-forward policy holds (or, pathologically, rises).

  (2) SPEED-FLOOR ARTIFACT CONTROL — does the policy EVER command slow vx (in open space, at the goal,
      post-collision)? Reports vx min / p01 / p05 / median / mean, the fraction of steps below a slow
      threshold, and the open-space-vs-near-contact means. This is the discriminator that separates a
      LEARNED fast-forward operating point (vx range reaches low but is rarely used) from an output-range
      or action-scaling CLAMP (low vx physically unreachable). Pair it with the open-loop apply() output
      (see open_loop_vs_eval_emitted_divergence.py) to decide which.

Complements: velocity_field_decomposition_by_distance.py (bins by distance-to-GOAL, not obstacle) and
command_responsiveness_probe.py (||Δcmd|| slope, not vx-magnitude floor).

Input  : a density-sweep eval dir laid out as <eval-dir>/intensity_<DEN>/{commands,trajectories,
         obstacle_positions}.npy (the standard V5 main.py-evaluate bundle). commands[...,0] = vx.
Output : JSON with per-density vx distribution stats + the clearance-binned braking curve; optional plot.

Usage:
  python braking_curve_and_speed_floor_probe.py --eval-dir <.../arm/seed_N/density> \
      --densities 0_04,0_08,0_12,0_16 --output braking.json [--plot braking.png] \
      [--robot-radius 0.3] [--obstacle-radius 0.3] [--slow-thresh 0.7] [--move-eps 1e-3]

Applicable when: explaining a collision-dominated / low-success velocity nav arm, or any density sweep
where you must know whether the policy modulates forward speed for obstacles and whether its speed
distribution is a learned choice vs a clamp. Promoted from d06-B1 (reanalysis_turn_2.py)."""
import argparse, json, os
import numpy as np


def load_cell(d):
    cmd = np.load(os.path.join(d, "commands.npy"))
    traj = np.load(os.path.join(d, "trajectories.npy"))
    obst = np.load(os.path.join(d, "obstacle_positions.npy"))
    return cmd, traj, obst


def cell_stats(cmd, traj, obst, robot_r, obst_r, slow, move_eps, dist_bins, bin_lbl):
    E, T, _ = cmd.shape
    vx_all, dist_all = [], []
    for e in range(E):
        mv = np.linalg.norm(np.diff(traj[e, :T + 1, :2], axis=0), axis=1)
        live = np.where(mv > move_eps)[0]
        last = live[-1] + 1 if len(live) else T
        ob = obst[e]
        ob = ob[np.abs(ob).max(1) < 900]
        if len(ob) == 0:
            continue
        p = traj[e, :last, :2]
        vx = cmd[e, :last, 0]
        dd = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2).min(1) - robot_r - obst_r
        vx_all.append(vx); dist_all.append(dd)
    vx = np.concatenate(vx_all); dist = np.concatenate(dist_all)
    curve = []
    for i in range(len(dist_bins) - 1):
        m = (dist >= dist_bins[i]) & (dist < dist_bins[i + 1])
        curve.append((bin_lbl[i], float(vx[m].mean()) if m.sum() else float("nan"), int(m.sum())))
    return {
        "vx_min": float(vx.min()), "vx_p01": float(np.percentile(vx, 1)),
        "vx_p05": float(np.percentile(vx, 5)), "vx_median": float(np.median(vx)),
        "vx_mean": float(vx.mean()), "vx_max": float(vx.max()),
        "frac_vx_slow": float((vx < slow).mean()),
        "open_mean_vx_gt3m": float(vx[dist > 3.0].mean()) if (dist > 3.0).sum() else float("nan"),
        "near_mean_vx_lt0p5m": float(vx[dist < 0.5].mean()) if (dist < 0.5).sum() else float("nan"),
        "curve": curve, "n": int(len(vx)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="arm density-sweep dir (contains intensity_<DEN>/)")
    ap.add_argument("--densities", default="0_04,0_08,0_12,0_16", help="comma list, underscore format")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--slow-thresh", type=float, default=0.7, help="vx below this counts as braking/slow")
    ap.add_argument("--move-eps", type=float, default=1e-3, help="frozen-tail truncation movement eps")
    a = ap.parse_args()

    dist_bins = [0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]
    bin_lbl = ["<1.0", "1.0-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", ">5.0"]
    dens = [d.strip() for d in a.densities.split(",")]
    out = {}
    for d in dens:
        cell = os.path.join(a.eval_dir, f"intensity_{d}")
        if not os.path.isdir(cell):
            print(f"  skip {d}: {cell} missing"); continue
        out[d] = cell_stats(*load_cell(cell), a.robot_radius, a.obstacle_radius,
                            a.slow_thresh, a.move_eps, dist_bins, bin_lbl)

    print(f"{'den':6} {'vx_min':>7} {'p05':>6} {'med':>6} {'mean':>6} {'open>3m':>8} {'near<.5m':>8} {'%slow':>7}")
    for d, s in out.items():
        print(f"{d:6} {s['vx_min']:7.3f} {s['vx_p05']:6.3f} {s['vx_median']:6.3f} {s['vx_mean']:6.3f} "
              f"{s['open_mean_vx_gt3m']:8.3f} {s['near_mean_vx_lt0p5m']:8.3f} {100*s['frac_vx_slow']:6.2f}%")
    print("\nbraking curve (mean vx by surface clearance):")
    for d, s in out.items():
        print(f"  {d}: " + " | ".join(f"{lbl}:{v:.3f}(n{n})" for lbl, v, n in s["curve"]))

    if a.plot and out:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        centers = [0.5, 1.25, 1.75, 2.5, 4.0, 6.0]
        plt.figure(figsize=(10, 6), dpi=100)
        for d, s in out.items():
            plt.plot(centers, [v for _, v, _ in s["curve"]], "-o", label=f"d{d}")
        plt.xlabel("surface clearance to nearest obstacle (m)"); plt.ylabel("mean commanded vx (m/s)")
        plt.title("braking curve (slows toward 0 clearance = reactive; flat = fast-forward)")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(a.plot)
        print(f"plot -> {a.plot}")

    json.dump(out, open(a.output, "w"), indent=2)
    print(f"json -> {a.output}")


if __name__ == "__main__":
    main()
