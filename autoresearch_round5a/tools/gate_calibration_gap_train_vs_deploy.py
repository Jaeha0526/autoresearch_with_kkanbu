#!/usr/bin/env python3
"""gate_calibration_gap_train_vs_deploy.py

CALIBRATION-GAP diagnostic for a thresholded/gated lever: is the gate centre calibrated
to where the DATA actually lives, or to an external (e.g. kinematic) number that lands in
the extreme tail? Builds a side-by-side inverse-TTC (rate-of-range-closure / surface
clearance) distribution of the TRAINING buffer (e.g. delta=0.04 DAgger coverage) vs the
DEPLOYMENT-at-failure-density rollouts (e.g. delta=0.16 eval), with ONE consistent
geometric definition, and reports:
  (a) the deployment mass above the gate centre and the buffer support there,
  (b) the gate centre that would give the buffer a >= --footprint mass, and whether those
      elevated states are genuine near-contact (clearance < --near-contact) or open space.

Decision it informs: if recalibrating the centre to give the buffer a footprint only opens
the gate in OPEN SPACE (buffer inverse-TTC mass is all low/benign), the lever is
UNCALIBRATABLE from that training coverage and the next lever must be invariance-by-
construction, not coverage tuning. If the elevated states ARE near-contact, the gate is
recalibratable -- but check whether they are already-in-contact (too late) vs the thin
anticipatory band.

Train side : --buffer = .npz with `obs` (N,obs_dim) [LIDAR at obs[:,goal:goal+beams]*range]
             and `lab` (N,>=2) teacher labels in [-1,1] (closing speed from commanded vel).
Deploy side: --eval-dir density-sweep dir; uses intensity_<density>/ trajectories.npy +
             obstacle_positions.npy + steps_to_goal.npy (world-frame geometric closure).

OUTPUT: --output JSON with tail percentiles both sides, frac above gate, and recalibration.

Usage:
  python gate_calibration_gap_train_vs_deploy.py \
      --buffer <.../dagger_buffer.npz> --eval-dir <.../kappa_X/density> \
      --density 0.16 --gate-centre 5.0 --output gap.json [--plot gap.png] \
      [--footprint 0.05] [--near-contact 0.6] [--max-velocity 1.5,0.8,1.2] \
      [--goal-dim 2 --num-beams 64 --max-lidar-range 10] \
      [--robot-radius 0.3 --obstacle-radius 0.3 --ctrl-dt 0.02 --sentinel 900]

Applicable when: a gated/thresholded lever (clearance/TTC braking gate, a reward trigger,
a switch threshold) is set from a kinematic/external constant and you need to know whether
it lands where the training & deployment data actually have mass. Pair with
gated_label_footprint_by_clearance.py (the train-side footprint) and
deployed_speed_by_inverse_ttc_gate_firing.py (the deployment-side conditioning).
"""
import argparse, glob, json, os, re
import numpy as np


def find_density_dir(eval_dir, density):
    for d in sorted(glob.glob(os.path.join(eval_dir, "intensity_*"))):
        m = re.search(r"intensity_(\d+)_(\d+)", os.path.basename(d))
        if m and abs(float(f"{m.group(1)}.{m.group(2)}") - density) < 1e-6:
            return d
    return None


def buffer_invttc(buf, maxv, goal, beams, maxr, rr):
    z = np.load(buf); obs, lab = z["obs"], z["lab"]
    lidar = obs[:, goal:goal + beams] * maxr
    ang = np.linspace(0, 2 * np.pi, beams, endpoint=False)
    imin = np.argmin(lidar, axis=1)
    rng = lidar[np.arange(lidar.shape[0]), imin]
    clr = np.maximum(rng - rr, 1e-3)
    vx = lab[:, 0] * maxv[0]; vy = lab[:, 1] * maxv[1]
    closing = vx * np.cos(ang[imin]) + vy * np.sin(ang[imin])
    inv = np.where(closing > 0, closing / clr, 0.0)
    return inv, clr


def deploy_invttc(ddir, rr, orad, dt, sentinel):
    cmd = np.load(f"{ddir}/commands.npy"); traj = np.load(f"{ddir}/trajectories.npy")
    obs = np.load(f"{ddir}/obstacle_positions.npy")
    stg_p = f"{ddir}/steps_to_goal.npy"
    stg = np.load(stg_p) if os.path.exists(stg_p) else None
    N, T = cmd.shape[0], cmd.shape[1]; surf = rr + orad
    inv_all, clr_all = [], []
    for e in range(N):
        s = int(stg[e]) if stg is not None else T; s = max(1, min(s, T))
        p = traj[e, :s]; v = (traj[e, 1:s+1] - p) / dt
        ob = obs[e]; ob = ob[np.abs(ob[:, 0]) < sentinel]
        if ob.shape[0] == 0:
            continue
        d = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2)
        ni = np.argmin(d, axis=1); nd = d[np.arange(s), ni]
        clr = np.maximum(nd - surf, 1e-3)
        to = ob[ni] - p; ton = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-9)
        closing = np.sum(v * ton, axis=1)
        inv_all.append(np.where(closing > 0, closing / clr, 0.0)); clr_all.append(clr)
    return np.concatenate(inv_all), np.concatenate(clr_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--density", type=float, default=0.16)
    ap.add_argument("--gate-centre", type=float, default=5.0)
    ap.add_argument("--footprint", type=float, default=0.05)
    ap.add_argument("--near-contact", type=float, default=0.6)
    ap.add_argument("--max-velocity", default="1.5,0.8,1.2")
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--max-lidar-range", type=float, default=10.0)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--sentinel", type=float, default=900.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    maxv = [float(x) for x in a.max_velocity.split(",")]

    binv, bclr = buffer_invttc(a.buffer, maxv, a.goal_dim, a.num_beams, a.max_lidar_range, a.robot_radius)
    dd = find_density_dir(a.eval_dir, a.density)
    if dd is None:
        raise SystemExit(f"no intensity dir for density {a.density} under {a.eval_dir}")
    dinv, dclr = deploy_invttc(dd, a.robot_radius, a.obstacle_radius, a.ctrl_dt, a.sentinel)

    PS = [50, 75, 90, 95, 99, 99.9]
    pct = lambda x: {str(p): float(np.percentile(x, p)) for p in PS}
    c_foot = float(np.percentile(binv, 100 * (1 - a.footprint)))
    above = binv > c_foot
    out = {
        "gate_centre": a.gate_centre,
        "buffer_pct": pct(binv), "deploy_pct": pct(dinv),
        "buffer_frac_above_gate": float(np.mean(binv > a.gate_centre)),
        "deploy_frac_above_gate": float(np.mean(dinv > a.gate_centre)),
        "recalibration": {
            "footprint_target": a.footprint,
            "gate_centre_for_footprint": c_foot,
            "frac_above_near_contact": float(np.mean(bclr[above] < a.near_contact)),
            "frac_above_open_space": float(np.mean(bclr[above] > 1.5)),
            "deploy_frac_gated_at_c": float(np.mean(dinv > c_foot)),
            "median_clearance_above": float(np.median(bclr[above])),
        }}
    json.dump(out, open(a.output, "w"), indent=2)
    print(f"gate centre {a.gate_centre}: buffer frac above={out['buffer_frac_above_gate']:.5f} "
          f"deploy frac above={out['deploy_frac_above_gate']:.5f}")
    print(f"buffer pct: {({k: round(v,2) for k,v in out['buffer_pct'].items()})}")
    print(f"deploy pct: {({k: round(v,2) for k,v in out['deploy_pct'].items()})}")
    r = out["recalibration"]
    print(f"for {int(100*a.footprint)}% buffer footprint -> gate centre {r['gate_centre_for_footprint']:.2f}; "
          f"those states near-contact(<{a.near_contact}m)={100*r['frac_above_near_contact']:.1f}% "
          f"open(>1.5m)={100*r['frac_above_open_space']:.1f}% median_clr={r['median_clearance_above']:.2f}m")

    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        for x, lab_, col in [(binv, f"buffer (train)", "tab:blue"), (dinv, f"deploy d={a.density}", "tab:red")]:
            xs = np.sort(x); ys = np.arange(1, len(xs)+1) / len(xs)
            ax.plot(xs, ys, label=lab_, color=col)
        ax.axvline(a.gate_centre, color="k", ls=":", label=f"gate centre {a.gate_centre}/s")
        ax.set_xlim(0, max(12, a.gate_centre * 2)); ax.set_ylim(0.9, 1.001)
        ax.set_xlabel("inverse-TTC = rate-of-closure / surface clearance (1/s)")
        ax.set_ylabel("CDF (upper tail)"); ax.legend(); ax.grid(alpha=0.3)
        fig.savefig(a.plot, bbox_inches="tight")


if __name__ == "__main__":
    main()
