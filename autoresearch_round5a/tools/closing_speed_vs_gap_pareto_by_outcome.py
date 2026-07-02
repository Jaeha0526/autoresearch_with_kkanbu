"""closing_speed_vs_gap_pareto_by_outcome.py

Event-level Pareto of carried CLOSING SPEED vs the GAP a nav policy actually reaches, split by
outcome — the instrument for "is a single short-range speed/commitment knob trading success
ACROSS densities?" (one lever, both sides of the Pareto, outcome set by gap geometry).

Per episode it locates the tightest-clearance point t* of the live trajectory, then computes:
  carried_vx = mean commanded vx over the APPROACH window (steps with surface clearance < --band,
               up to t*) — the carried closing speed into the gap;
  min_clr    = surface clearance at t* — how tight a gap the robot reached;
  outcome    = success (reached goal: steps_to_goal < T) / collision (trajectory froze AND terminal
               surface clearance < --contact) / timeout (froze far from any obstacle).
It pools over seeds and reports, per density and outcome, the carried_vx and min_clr distributions,
plus the load-bearing contrast: do the EXTREME-density collisions and the MODERATE-density
tight-gap successes share the SAME carried_vx (=> one lever), with outcome decided by gap geometry?
A scatter (carried_vx vs min_clr, colored by outcome) is the visual.

Discriminator: if collisions are the UNDER-BRAKED tail (carried_vx least-negative / forward) and the
same carried-speed regime threads moderate-density wider gaps to success but charges through the
extreme-density tighter gaps, the cross-density success TRADE is event-forced, not an aggregate
correlation. If instead collisions sit at the braking FLOOR (fully braked but cornered), the failure
is physical enclosure, not a speed-commitment lever.

Input  : standard V5 main.py-evaluate bundle. --eval-dir may point at a single density-sweep dir
         (intensity_<DEN>/ cells) or a parent with seed_<S>/density/ (use --seeds). Each cell needs
         commands/trajectories/obstacle_positions/steps_to_goal .npy ; commands[...,0]=vx.
Output : JSON (per-density per-outcome carried_vx/min_clr summary + the Pareto contrast) + printed
         table; optional scatter plot.

Usage:
  python closing_speed_vs_gap_pareto_by_outcome.py --eval-dir <.../eval> --seeds 1,2,3 \
      --densities 0.12,0.16 --output pareto.json [--plot pareto.png] \
      [--band 1.0] [--contact 0.10] [--tight 0.6] [--robot-radius 0.3] [--obstacle-radius 0.3]

Applicable when: any collision-dominated nav density sweep (ANY paradigm) where you suspect a single
speed/commitment knob (entropy, reward weight, discount, clip, ...) lifts moderate densities while
crashing extreme ones. Distinct from failure_closest_approach_by_outcome.py (closest-approach
endpoint by outcome) — this is the carried-speed-vs-gap lever-tradeoff scatter. Promoted from
pure_rl-B1 (reanalysis_turn_3.py, kkanbu-directed register turn).
"""
import argparse
import json
import os

import numpy as np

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
            np.load(os.path.join(d, "obstacle_positions.npy")),
            np.load(os.path.join(d, "steps_to_goal.npy")))


def events(cmd, traj, obst, stg, robot_r, obst_r, band, contact):
    E, T, _ = cmd.shape
    rows = []  # (outcome, carried_vx, min_clr, n_approach)
    for e in range(E):
        mv = np.linalg.norm(np.diff(traj[e, :T + 1, :2], axis=0), axis=1)
        live = np.where(mv > MOVE_EPS)[0]
        last = (live[-1] + 1) if len(live) else T
        if last < 3:
            continue
        ob = obst[e]
        ob = ob[np.abs(ob).max(1) < 900]
        if len(ob) == 0:
            continue
        p = traj[e, :last, :2]
        vx = cmd[e, :last, 0]
        clr = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2).min(1) - robot_r - obst_r
        tstar = int(np.argmin(clr))
        min_clr = float(clr[tstar])
        appr = (np.arange(last) <= tstar) & (clr < band)
        carried = float(vx[appr].mean()) if appr.any() else float("nan")
        reached = stg[e] < T
        terminal_clr = float(clr[-1])
        if reached:
            outcome = "success"
        elif terminal_clr < contact:
            outcome = "collision"
        else:
            outcome = "timeout"
        rows.append((outcome, carried, min_clr, int(appr.sum())))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="density-sweep dir, or a parent with seed_<S>/density/ (use --seeds)")
    ap.add_argument("--seeds", default="", help="comma seeds to pool (e.g. 1,2,3); omit for single dir")
    ap.add_argument("--densities", default="0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--band", type=float, default=1.0, help="approach window: clearance < band (m)")
    ap.add_argument("--contact", type=float, default=0.10, help="surface clearance < this at freeze => collision")
    ap.add_argument("--tight", type=float, default=0.6, help="min_clr threshold for a 'tight-gap' traversal")
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] or [None]
    dens = [d.strip() for d in a.densities.split(",") if d.strip()]
    pool = {d: [] for d in dens}
    for seed in seeds:
        for den in dens:
            cell = _resolve_cell(a.eval_dir, seed, den)
            if cell is None:
                continue
            pool[den].extend(events(*load_cell(cell), a.robot_radius, a.obstacle_radius, a.band, a.contact))

    summary = {}
    for den in dens:
        rows = [r for r in pool[den] if not np.isnan(r[1]) and r[3] >= 3]
        summary[den] = {"n_with_approach": len(rows)}
        print(f"\n===== δ{den}  (episodes with a real <{a.band}m approach: {len(rows)}) =====")
        print(f"{'outcome':10} {'n':>5} {'carried_vx mean':>16} {'(std)':>7} {'min_clr mean':>13} {'(std)':>7}")
        for oc in ("success", "collision", "timeout"):
            cv = np.array([r[1] for r in rows if r[0] == oc])
            mc = np.array([r[2] for r in rows if r[0] == oc])
            if len(cv) == 0:
                continue
            summary[den][oc] = {"n": int(len(cv)), "carried_vx_mean": float(cv.mean()),
                                "carried_vx_std": float(cv.std()), "min_clr_mean": float(mc.mean()),
                                "min_clr_std": float(mc.std())}
            print(f"{oc:10} {len(cv):5d} {cv.mean():16.3f} {cv.std():7.3f} {mc.mean():13.3f} {mc.std():7.3f}")

    # Pareto contrast: extreme-density collisions vs each density's tight-gap successes
    print(f"\n===== Pareto contrast: carried_vx in the <{a.band}m approach =====")
    pareto = {}
    for den in dens:
        rows = [r for r in pool[den] if not np.isnan(r[1]) and r[3] >= 3]
        coll = np.array([r[1] for r in rows if r[0] == "collision"])
        succ_tight = np.array([r[1] for r in rows if r[0] == "success" and r[2] < a.tight])
        pareto[den] = {
            "collision_carried_vx": [float(coll.mean()) if len(coll) else float("nan"),
                                     float(coll.std()) if len(coll) else float("nan"), int(len(coll))],
            "success_tight_carried_vx": [float(succ_tight.mean()) if len(succ_tight) else float("nan"),
                                         float(succ_tight.std()) if len(succ_tight) else float("nan"),
                                         int(len(succ_tight))],
        }
        c, s = pareto[den]["collision_carried_vx"], pareto[den]["success_tight_carried_vx"]
        print(f"δ{den} COLLISIONS:               carried_vx = {c[0]:.3f} ± {c[1]:.3f} (n={c[2]})")
        print(f"δ{den} SUCCESSES thru <{a.tight}m gap: carried_vx = {s[0]:.3f} ± {s[1]:.3f} (n={s[2]})")
    summary["pareto"] = pareto

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        col = {"success": "tab:green", "collision": "tab:red", "timeout": "tab:gray"}
        n = len(dens)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 6), dpi=100, sharey=True, sharex=True)
        if n == 1:
            axes = [axes]
        for ax, den in zip(axes, dens):
            rows = [r for r in pool[den] if not np.isnan(r[1]) and r[3] >= 3]
            for oc in ("success", "collision", "timeout"):
                xs = [r[2] for r in rows if r[0] == oc]
                ys = [r[1] for r in rows if r[0] == oc]
                ax.scatter(xs, ys, s=8, alpha=0.4, c=col[oc], label=f"{oc} (n={len(xs)})")
            ax.axvline(a.contact, ls=":", c="k", lw=0.8)
            ax.set_title(f"δ{den}"); ax.set_xlabel("min surface clearance reached (m)")
            ax.set_xlim(-0.2, 2.5); ax.legend(fontsize=7)
        axes[0].set_ylabel(f"carried vx in <{a.band}m approach (m/s)")
        fig.suptitle("carried closing-speed vs gap reached (same lever, both sides of the Pareto)")
        fig.tight_layout(); fig.savefig(a.plot); print(f"\nplot -> {a.plot}")

    with open(a.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
