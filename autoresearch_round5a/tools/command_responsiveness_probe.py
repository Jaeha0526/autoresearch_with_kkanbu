"""Closed-loop command-responsiveness probe: does a nav policy modulate as obstacles approach?

Cheap, no-retrain, no-network falsifier (pure numpy on saved rollouts). For two arms A/B,
per density, tests three signatures of a low-authority / frozen-control policy:
  (1) command magnitude (is one arm weaker in raw output?).
  (2) lag-1 temporal autocorrelation of the velocity command (raw smoothness/inertia).
  (3) HEADLINE: d||Δcommand|| / d(-distance_to_nearest_obstacle) -- regress per-step command
      change against an APPROACHING obstacle (d<2.5m), plus a binned ||Δcmd||-vs-distance table.
      A responsive avoider's command-change RISES sharply as an obstacle nears (decisive arc);
      a frozen/gain-collapsed policy stays FLAT. The slope/binned-rise is the discriminator.

INPUT: --on-base / --off-base (each = an eval/<arm>/seed_N/density dir holding
intensity_<d>/{commands,trajectories,obstacle_positions}.npy from main.py-evaluate),
--densities (list), --output JSON.
OUTPUT (JSON, per arm×density): mean command magnitude, lag-1 autocorr (vx, vyaw),
binned ||Δcmd|| vs nearest-obstacle distance, and slope d||Δcmd||/d(-d) for d<2.5m.

Pure numpy on the recorded arrays; no network, no retrain. Single-arm use: pass the same
dir to --on-base and --off-base, or read one arm's block of the output.
"""
import argparse, json, os
import numpy as np

SENTINEL = 100.0  # obstacle padding lives at -1000; ignore |coord|>SENTINEL


def valid_len(traj):
    """Last step index where the robot is still moving (truncate frozen post-termination tail)."""
    disp = np.linalg.norm(np.diff(traj, axis=0), axis=1)  # (T,)
    moving = np.where(disp > 1e-4)[0]
    return int(moving[-1]) + 1 if len(moving) else 0


def nearest_obs_dist(pos, obs):
    """min distance from pos (2,) to any real obstacle row of obs (N,2)."""
    real = obs[(np.abs(obs) < SENTINEL).all(1)]
    if real.shape[0] == 0:
        return np.inf
    return float(np.linalg.norm(real - pos[None], axis=1).min())


def arm_density(eval_dir):
    cmds = np.load(os.path.join(eval_dir, "commands.npy"))        # (E,T,3)
    traj = np.load(os.path.join(eval_dir, "trajectories.npy"))    # (E,T+1,2)
    obs = np.load(os.path.join(eval_dir, "obstacle_positions.npy"))  # (E,N,2)
    E, T = cmds.shape[0], cmds.shape[1]

    mags, ac_vx, ac_vyaw = [], [], []
    d_list, dcmd_list = [], []        # per-step nearest-obstacle dist & ||Δcmd||
    for e in range(E):
        L = min(valid_len(traj[e]), T)
        if L < 5:
            continue
        c = cmds[e, :L]               # (L,3)
        mags.append(np.linalg.norm(c, axis=1).mean())
        # lag-1 autocorr per channel
        for ch, store in ((0, ac_vx), (2, ac_vyaw)):
            x = c[:, ch]
            if x.std() > 1e-6:
                store.append(float(np.corrcoef(x[:-1], x[1:])[0, 1]))
        dcmd = np.linalg.norm(np.diff(c, axis=0), axis=1)         # (L-1,)
        for t in range(1, L):
            d = nearest_obs_dist(traj[e, t], obs[e])
            if np.isfinite(d):
                d_list.append(d)
                dcmd_list.append(dcmd[t - 1])

    d_arr = np.asarray(d_list)
    dcmd_arr = np.asarray(dcmd_list)
    # binned ||Δcmd|| vs distance-to-nearest-obstacle
    edges = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    binned = []
    for i in range(len(edges) - 1):
        m = (d_arr >= edges[i]) & (d_arr < edges[i + 1])
        if m.sum() >= 30:
            binned.append({"d_range": [edges[i], edges[i + 1]], "n": int(m.sum()),
                           "mean_dcmd": round(float(dcmd_arr[m].mean()), 5)})
    # slope of ||Δcmd|| vs (-d) in the approach regime d<2.5m
    appr = d_arr < 2.5
    slope = None
    if appr.sum() >= 50:
        x = -d_arr[appr]              # increasing as obstacle nears
        y = dcmd_arr[appr]
        slope = float(np.polyfit(x, y, 1)[0])
    return {
        "n_valid_steps": int(d_arr.shape[0]),
        "mean_command_magnitude": round(float(np.mean(mags)), 5),
        "lag1_autocorr_vx": round(float(np.mean(ac_vx)), 5) if ac_vx else None,
        "lag1_autocorr_vyaw": round(float(np.mean(ac_vyaw)), 5) if ac_vyaw else None,
        "dcmd_vs_obstacle_distance_binned": binned,
        "slope_dcmd_vs_approach_d<2.5": round(slope, 6) if slope is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--on-base", required=True, help="eval/on/seed_1/density dir")
    ap.add_argument("--off-base", required=True, help="eval/off/seed_1/density dir")
    ap.add_argument("--densities", nargs="+", default=["0_04", "0_12", "0_16"])
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    res = {}
    for arm, base in (("ON", a.on_base), ("OFF", a.off_base)):
        for d in a.densities:
            res[f"{arm}_{d}"] = arm_density(os.path.join(base, f"intensity_{d}"))
    json.dump(res, open(a.output, "w"), indent=2)
    # compact print
    print(f'{"key":10} {"mag":>7} {"ac_vx":>7} {"ac_vyaw":>8} {"slope(Δcmd vs −d, d<2.5)":>26}')
    for k, v in res.items():
        print(f'{k:10} {v["mean_command_magnitude"]:>7.3f} {str(v["lag1_autocorr_vx"]):>7} '
              f'{str(v["lag1_autocorr_vyaw"]):>8} {str(v["slope_dcmd_vs_approach_d<2.5"]):>26}')
    print("\nBinned ||Δcmd|| vs distance-to-nearest-obstacle:")
    for k, v in res.items():
        b = " | ".join(f'{x["d_range"][0]}-{x["d_range"][1]}m:{x["mean_dcmd"]:.4f}(n{x["n"]})'
                       for x in v["dcmd_vs_obstacle_distance_binned"])
        print(f'  {k}: {b}')


if __name__ == "__main__":
    main()
