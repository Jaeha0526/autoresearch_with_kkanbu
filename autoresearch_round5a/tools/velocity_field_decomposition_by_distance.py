"""velocity_field_decomposition_by_distance.py

Paradigm-agnostic behavioral diagnostic for a navigation policy: decompose the
realized + commanded velocity field as a function of REMAINING-DISTANCE-TO-GOAL,
to read the MECHANISM of goal pursuit rather than just the success score.

For each per-step sample it bins (by remaining distance to goal):
  - goalward_vel : realized displacement . unit-vector-to-goal  (m/step, frame-free)
  - real_speed   : realized planar speed                        (m/step)
  - cmd_speed    : commanded planar speed |vx,vy|               (body-frame magnitude)
  - cmd_yaw      : |commanded vyaw|
  - dir_entropy  : normalized circular entropy of realized heading (0=coherent,1=isotropic)
  - mean_resultant : |mean unit movement vector| (1=coherent single dir, 0=isotropic)

This cleanly separates three failure mechanisms that all look like "low success":
  * goal-pursuit CAPTURE RADIUS / myopia hover : cmd_speed collapses + goalward_vel ->0
    + dir_entropy ->1 + mean_resultant ->0 beyond some distance (diffusion below signal).
  * CIRCLING at speed : cmd_speed stays high but dir_entropy high / goalward_vel ~0.
  * coherent NON-GOAL drift : mean_resultant stays high but pointing away from goal.

NOTE on frames: per-step robot yaw is usually NOT logged, so goalward projection and
heading entropy use REALIZED world-frame velocity (trajectory diffs) — the physical
effect of command+yaw. Command magnitudes are frame-invariant.

Input: a single density/intensity eval dir containing trajectories.npy (N,T+1,>=2),
commands.npy (N,T,>=2), goal_positions.npy (N,>=2), steps_to_goal.npy (N,).

Usage:
  python velocity_field_decomposition_by_distance.py \
      --eval-dir <.../density/intensity_0_01> --output field.json \
      [--episodes all|timeout|success] [--episode-length 3000] [--plot field.png]

Applicable when: explaining WHY a nav policy (any paradigm) fails on a density sweep —
goal-pursuit coherence vs distance, myopia/horizon-truncation, hover-vs-circle, OOD
behavioral degradation. First used on d11-B1 (privileged_rl discount-shortening myopia).
"""
import argparse, json, os
import numpy as np

DEFAULT_BINS = [0, 2, 4, 6, 8, 10, 12, 14, 17, 20, 24, 28, 34]


def circ_entropy(angles_rad, nbins=12):
    if len(angles_rad) < 5:
        return float("nan")
    h, _ = np.histogram(np.asarray(angles_rad) % (2 * np.pi), bins=nbins, range=(0, 2 * np.pi))
    p = h / max(h.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(nbins))


def decompose(eval_dir, episodes="all", episode_length=3000, bins=DEFAULT_BINS):
    traj = np.load(os.path.join(eval_dir, "trajectories.npy"))
    cmd = np.load(os.path.join(eval_dir, "commands.npy"))
    goals = np.load(os.path.join(eval_dir, "goal_positions.npy"))
    stg_path = os.path.join(eval_dir, "steps_to_goal.npy")
    stg = np.load(stg_path) if os.path.exists(stg_path) else None

    N = traj.shape[0]
    if stg is not None:
        reached = (stg > 0) & (stg < episode_length)
        if episodes == "timeout":
            idx = np.where(~reached)[0]
        elif episodes == "success":
            idx = np.where(reached)[0]
        else:
            idx = np.arange(N)
    else:
        idx = np.arange(N)

    nb = len(bins) - 1
    acc = {k: [[] for _ in range(nb)] for k in
           ["gv", "rs", "cs", "cy", "ang", "uv"]}
    for ei in idx:
        pos = traj[ei, :episode_length + 1, :2]
        g = goals[ei, :2]
        dpos = np.diff(pos, axis=0)
        spd = np.linalg.norm(dpos, axis=1)
        to = g[None, :] - pos[:-1]
        rem = np.linalg.norm(to, axis=1)
        ug = to / (rem[:, None] + 1e-9)
        gproj = np.sum(dpos * ug, axis=1)
        ang = np.arctan2(dpos[:, 1], dpos[:, 0])
        cs = np.linalg.norm(cmd[ei, :, :2], axis=1)
        cy = np.abs(cmd[ei, :, 2]) if cmd.shape[2] > 2 else np.zeros(len(cs))
        moving = spd > 1e-4
        for j in range(len(dpos)):
            r = rem[j]
            for bi in range(nb):
                if bins[bi] <= r < bins[bi + 1]:
                    acc["gv"][bi].append(gproj[j]); acc["rs"][bi].append(spd[j])
                    acc["cs"][bi].append(cs[j]); acc["cy"][bi].append(cy[j])
                    if moving[j]:
                        acc["ang"][bi].append(ang[j])
                        acc["uv"][bi].append(dpos[j] / spd[j])
                    break

    rows = []
    for bi in range(nb):
        if not acc["gv"][bi]:
            continue
        uv = np.array(acc["uv"][bi]) if acc["uv"][bi] else np.zeros((0, 2))
        rows.append({
            "dist_lo": bins[bi], "dist_hi": bins[bi + 1],
            "center": (bins[bi] + bins[bi + 1]) / 2,
            "n": len(acc["gv"][bi]),
            "goalward_vel": float(np.mean(acc["gv"][bi])),
            "real_speed": float(np.mean(acc["rs"][bi])),
            "cmd_speed": float(np.mean(acc["cs"][bi])),
            "cmd_yaw": float(np.mean(acc["cy"][bi])),
            "dir_entropy": circ_entropy(acc["ang"][bi]),
            "mean_resultant": float(np.linalg.norm(uv.mean(axis=0))) if len(uv) > 5 else float("nan"),
        })
    return {"eval_dir": eval_dir, "episodes": episodes, "bins": bins, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="single density/intensity_* eval dir")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--episodes", default="all", choices=["all", "timeout", "success"])
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--plot", default=None, help="optional PNG path")
    args = ap.parse_args()

    res = decompose(args.eval_dir, args.episodes, args.episode_length)
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(f"{'dist':>8} {'n':>7} {'goalwardV':>10} {'cmdSpd':>8} {'cmdYaw':>8} {'dirEnt':>8} {'meanDir':>8}")
    for r in res["rows"]:
        label = "%g-%g" % (r["dist_lo"], r["dist_hi"])
        print(f"{label:>8} {r['n']:>7} {r['goalward_vel']:>10.4f} "
              f"{r['cmd_speed']:>8.3f} {r['cmd_yaw']:>8.3f} {r['dir_entropy']:>8.3f} {r['mean_resultant']:>8.3f}")
    print(f"\nwrote {args.output}")

    if args.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        c = [r["center"] for r in res["rows"]]
        fig, ax = plt.subplots(1, 3, figsize=(10, 6), dpi=100)
        ax[0].plot(c, [r["goalward_vel"] for r in res["rows"]], "o-"); ax[0].axhline(0, color="k", lw=.6)
        ax[0].set_title("goalward realized vel"); ax[0].set_xlabel("remaining dist (m)")
        ax[1].plot(c, [r["cmd_speed"] for r in res["rows"]], "o-")
        ax[1].set_title("commanded planar speed"); ax[1].set_xlabel("remaining dist (m)")
        ax[2].plot(c, [r["dir_entropy"] for r in res["rows"]], "o-")
        ax[2].set_title("realized-heading entropy"); ax[2].set_xlabel("remaining dist (m)")
        plt.tight_layout(); plt.savefig(args.plot); print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
