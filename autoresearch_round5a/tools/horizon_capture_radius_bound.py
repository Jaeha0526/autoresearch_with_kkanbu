"""horizon_capture_radius_bound.py

Sweep-level design tool: turn a discount/horizon A/B (or sweep) into an actionable
min-gamma-for-arena-radius BOUND.

For >=2 trained runs that differ in PPO discount gamma, evaluated in the SAME clean
(obstacle-free / lowest-density) setting, it measures the goal-pursuit CAPTURE RADIUS
(the remaining-distance at which commanded planar speed crosses the midpoint between the
far-range hover floor and the near-range max), fits capture-radius vs effective horizon
H_eff = 1/(1-gamma), and emits the bound:

    R_capture(meters) ~ K * v_step * H_eff      (linear in effective horizon)
    => to keep goal-pursuit coherent out to goal-distribution radius R_max:
           gamma >= 1 - (K*v_step)/R_max

This converts a NEGATIVE discount-shortening result (myopia crater) into a positive
guardrail for sibling horizon-tuning streams. First used on d11-B1: gamma=0.985 -> radius
9.2m vs gamma=0.9951 (anchor) -> 31m (no hover in the 30x30 arena); the anchor gamma sits
right at the minimum safe horizon for the arena.

NOTE: this is a SWEEP-level tool (bends the --eval-dir convention into --eval-dirs): pass
one clean-density eval dir per gamma. Each dir needs trajectories.npy + commands.npy +
goal_positions.npy. It imports the binning from velocity_field_decomposition_by_distance.py.

Usage:
  python horizon_capture_radius_bound.py \
      --eval-dirs '<dir_g1>,<dir_g2>[,<dir_g3>]' \
      --gammas '0.985,0.9951' \
      --output bound.json \
      [--arena-radii '20,25,28,30'] [--hover-floor 0.16] [--max-speed 1.4] \
      [--episode-length 3000] [--plot bound.png]

Applicable when: any future privileged_rl / pure_rl discount-or-horizon tuning stream wants
to know how short a horizon is still safe for the arena's goal-distance distribution.
"""
import argparse, json, os
import numpy as np
from velocity_field_decomposition_by_distance import decompose, DEFAULT_BINS


def capture_radius(rows, hover_floor=0.16, max_speed=1.4, frac=0.5):
    thr = hover_floor + frac * (max_speed - hover_floor)
    c = np.array([r["center"] for r in rows])
    s = np.array([r["cmd_speed"] for r in rows])
    last = 0.0
    for i in range(len(c)):
        if s[i] >= thr:
            last = c[i]
        else:
            if i > 0 and s[i - 1] >= thr:
                t = (s[i - 1] - thr) / (s[i - 1] - s[i] + 1e-9)
                return float(c[i - 1] + t * (c[i] - c[i - 1]))
            break
    return float(last)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", required=True, help="comma-sep clean-density eval dirs, one per gamma")
    ap.add_argument("--gammas", required=True, help="comma-sep discount gammas, aligned with --eval-dirs")
    ap.add_argument("--output", required=True)
    ap.add_argument("--arena-radii", default="20,25,28,30")
    ap.add_argument("--hover-floor", type=float, default=0.16)
    ap.add_argument("--max-speed", type=float, default=1.4)
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    dirs = [d.strip() for d in args.eval_dirs.split(",")]
    gammas = [float(g) for g in args.gammas.split(",")]
    assert len(dirs) == len(gammas) >= 2, "need >=2 aligned eval-dirs/gammas"

    points = []
    for d, g in zip(dirs, gammas):
        res = decompose(d, episodes="all", episode_length=args.episode_length, bins=DEFAULT_BINS)
        R = capture_radius(res["rows"], args.hover_floor, args.max_speed)
        Heff = 1.0 / (1.0 - g)
        # inside-radius goalward speed (m/step): mean over bins within max(R,2)
        inside = [r["goalward_vel"] for r in res["rows"]
                  if r["center"] <= max(R, 2) and not np.isnan(r["goalward_vel"])]
        vstep = float(np.mean(inside)) if inside else float("nan")
        points.append({"eval_dir": d, "gamma": g, "H_eff": Heff,
                       "capture_radius_m": R, "v_step_m_per_step": vstep})
        print(f"gamma={g}: H_eff={Heff:.1f} steps  capture_radius={R:.1f} m  v_step={vstep:.4f}")

    # fit K from the run with the SMALLEST radius (the one that actually shows a crossover
    # inside the arena; runs with no crossover give a lower-bound radius == arena edge).
    fitpt = min(points, key=lambda p: p["capture_radius_m"])
    Kvstep = fitpt["capture_radius_m"] / fitpt["H_eff"]  # K*v_step (m per H_eff-step)
    K = Kvstep / (fitpt["v_step_m_per_step"] + 1e-9)
    bound = {}
    for Rmax in [float(x) for x in args.arena_radii.split(",")]:
        gmin = 1 - Kvstep / Rmax
        bound[f"R_max={Rmax}m"] = {"gamma_min": round(gmin, 4), "H_eff_min": round(1 / (1 - gmin), 0)}
    out = {"points": points, "fit_K_times_vstep_m_per_Heffstep": Kvstep, "K_dimensionless": K,
           "bound_min_gamma_for_arena_radius": bound}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nfit: R_capture(m) ~ {Kvstep:.3f} * H_eff   (K~{K:.2f})")
    for k, v in bound.items():
        print(f"  {k}: gamma >= {v['gamma_min']}  (H_eff >= {v['H_eff_min']:.0f})")
    print(f"wrote {args.output}")

    if args.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        He = np.array([p["H_eff"] for p in points])
        Rm = np.array([p["capture_radius_m"] for p in points])
        xs = np.linspace(0, He.max() * 1.2, 50)
        plt.figure(figsize=(10, 6), dpi=100)
        plt.plot(xs, Kvstep * xs, "k--", label=f"R ~ {Kvstep:.3f}·H_eff")
        plt.scatter(He, Rm, s=80, zorder=5)
        for p in points:
            plt.annotate(f"γ={p['gamma']}", (p["H_eff"], p["capture_radius_m"]))
        plt.xlabel("effective horizon 1/(1-γ) [steps]"); plt.ylabel("goal-pursuit capture radius (m)")
        plt.title("Horizon → reachable-distance bound"); plt.legend()
        plt.tight_layout(); plt.savefig(args.plot); print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
