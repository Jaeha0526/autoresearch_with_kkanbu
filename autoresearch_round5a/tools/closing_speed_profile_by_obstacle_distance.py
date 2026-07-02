#!/usr/bin/env python3
"""closing_speed_profile_by_obstacle_distance.py

Obstacle-frame velocity diagnostic for a navigation policy: bin the COMMANDED vx
(body-frame forward) and the REALIZED closing-speed (world-frame velocity component
toward the nearest obstacle) by SURFACE-distance-to-nearest-obstacle, from a standard
V5 evaluator density-sweep bundle.

This is the obstacle-frame COMPLEMENT to `velocity_field_decomposition_by_distance.py`
(which bins by distance-to-GOAL). Use this one to answer reactive-braking / closing-speed
questions: WHERE relative to the obstacles does the policy decelerate, and does it brake
ANTICIPATORILY (outside a gate radius) or only REACTIVELY (inside it)?

Splits each density's samples at a configurable --gate radius (e.g. a reward gate
distance) into inside-gate vs outside-gate commanded-vx, so you can read directly whether
a gated reward term induced anticipatory braking beyond its trigger range or only a
last-moment transient inside it.

First used on d10-B2 (closing-speed-commitment penalty): showed the policy learned to
brake OUTSIDE the 1.0 m gate yet did not reduce terminal near-contact closing speed at the
useful coefficient — only over-braking coefficients cut impact speed, and those induced
tip-over falls.

INPUT : --eval-dir = a density-sweep dir containing intensity_<d>/ subdirs, each with
        trajectories.npy (N,T+1,2), commands.npy (N,T,>=1), obstacle_positions.npy
        (N,M,2 with sentinel padding rows). Run it once per arm to compare arms.
OUTPUT: --output JSON with, per density, the per-bin mean cmd_vx / realized closing-speed /
        realized speed, the per-bin step counts, and the inside/outside-gate cmd_vx split.

Usage:
  python closing_speed_profile_by_obstacle_distance.py \
      --eval-dir <.../density> --output prof.json \
      [--densities 0.12,0.16] [--gate 1.0] [--obstacle-radius 0.3] \
      [--ctrl-dt 0.02] [--sentinel -999] [--bins 0,0.5,1.0,1.5,2.0,3.0,5.0] [--plot prof.png]

Applicable when: explaining a reactive-braking / closing-speed reward lever, or any
"does the policy anticipate obstacles vs react at the last moment" question, on a V5
density-sweep eval bundle. Pair with collision_reaction_geometry_by_density.py (collision
geometry) and velocity_field_decomposition_by_distance.py (goal-frame).
"""
import argparse, glob, json, os, re
import numpy as np


def find_densities(eval_dir, want):
    out = []
    for d in sorted(glob.glob(os.path.join(eval_dir, "intensity_*"))):
        m = re.search(r"intensity_(\d+)_(\d+)", os.path.basename(d))
        if m:
            dv = float(f"{m.group(1)}.{m.group(2)}")
            if (not want) or any(abs(dv - w) < 1e-6 for w in want):
                out.append((dv, d))
    return out


def analyze_density(D, bins, gate, obs_r, ctrl_dt, sentinel):
    traj = np.load(f"{D}/trajectories.npy")            # (N,T+1,2)
    cmd = np.load(f"{D}/commands.npy")                 # (N,T,>=1)
    obs = np.load(f"{D}/obstacle_positions.npy")       # (N,M,2)
    N, T = cmd.shape[0], cmd.shape[1]
    nb = len(bins) - 1
    s_cmdvx = np.zeros(nb); s_close = np.zeros(nb); s_spd = np.zeros(nb); cnt = np.zeros(nb)
    for ep in range(N):
        p = traj[ep, :T]; pn = traj[ep, 1:T + 1]
        vel = (pn - p) / ctrl_dt
        ob = obs[ep]; ob = ob[ob[:, 0] > sentinel]
        if len(ob) == 0:
            continue
        d = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2)   # (T,M)
        jmin = d.argmin(axis=1)
        dmin = d[np.arange(T), jmin] - obs_r
        u = ob[jmin] - p
        un = np.linalg.norm(u, axis=1, keepdims=True); un[un < 1e-6] = 1e-6
        u = u / un
        close = (vel * u).sum(axis=1)
        spd = np.linalg.norm(vel, axis=1)
        cmdvx = cmd[ep, :, 0]
        moving = spd > 0.02
        idx = np.digitize(dmin, bins) - 1
        for b in range(nb):
            m = (idx == b) & moving
            if m.any():
                s_cmdvx[b] += cmdvx[m].sum(); s_close[b] += close[m].sum()
                s_spd[b] += spd[m].sum(); cnt[b] += m.sum()
    cs = np.where(cnt == 0, 1, cnt)
    gi = int(np.searchsorted(bins, gate)) - 1   # bins fully inside the gate
    gi = max(1, gi)
    in_w = cnt[:gi]; out_w = cnt[gi:]
    in_vx = float(np.average((s_cmdvx / cs)[:gi], weights=in_w + 1e-9)) if cnt[:gi].sum() else None
    out_vx = float(np.average((s_cmdvx / cs)[gi:], weights=out_w + 1e-9)) if cnt[gi:].sum() else None
    return {
        "bins_m": bins.tolist(),
        "n_steps_per_bin": cnt.astype(int).tolist(),
        "mean_cmd_vx": (s_cmdvx / cs).tolist(),
        "mean_realized_closing_speed": (s_close / cs).tolist(),
        "mean_realized_speed": (s_spd / cs).tolist(),
        "gate_m": gate,
        "cmd_vx_inside_gate": in_vx,
        "cmd_vx_outside_gate": out_vx,
        "cmd_vx_outside_minus_inside": (None if in_vx is None or out_vx is None else out_vx - in_vx),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="density-sweep dir with intensity_<d>/ subdirs")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--densities", default="", help="comma list e.g. 0.12,0.16 (default: all found)")
    ap.add_argument("--gate", type=float, default=1.0, help="gate radius (m) for inside/outside split")
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--sentinel", type=float, default=-999.0, help="obstacle-padding rows have x<=this")
    ap.add_argument("--bins", default="0,0.5,1.0,1.5,2.0,3.0,5.0", help="surface-dist bin edges (m)")
    ap.add_argument("--plot", default="", help="optional PNG path")
    a = ap.parse_args()
    want = [float(x) for x in a.densities.split(",") if x.strip()] if a.densities else []
    bins = np.array([float(x) for x in a.bins.split(",")])
    dens = find_densities(a.eval_dir, want)
    res = {"eval_dir": a.eval_dir, "params": vars(a), "by_density": {}}
    for dv, D in dens:
        res["by_density"][f"{dv}"] = analyze_density(D, bins, a.gate, a.obstacle_radius, a.ctrl_dt, a.sentinel)
    json.dump(res, open(a.output, "w"), indent=1)
    print("wrote", a.output)
    for dv, _ in dens:
        r = res["by_density"][f"{dv}"]
        print(f"d={dv}: cmd_vx inside-gate={r['cmd_vx_inside_gate']}, outside-gate={r['cmd_vx_outside_gate']}")
    if a.plot and dens:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            centers = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
            fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=100)
            for dv, _ in dens:
                r = res["by_density"][f"{dv}"]
                ax[0].plot(centers, r["mean_cmd_vx"], marker="o", label=f"d={dv}")
                ax[1].plot(centers, r["mean_realized_closing_speed"], marker="o", label=f"d={dv}")
            for ax_, t in zip(ax, ["commanded vx (body fwd)", "realized closing-speed to nearest obs"]):
                ax_.axvline(a.gate, ls="--", c="gray"); ax_.set_xlabel("surface dist to nearest obstacle (m)")
                ax_.set_title(t); ax_.legend(fontsize=7); ax_.grid(alpha=0.3)
            plt.tight_layout(); plt.savefig(a.plot); print("wrote", a.plot)
        except Exception as e:
            print("plot skipped:", e)


if __name__ == "__main__":
    main()
