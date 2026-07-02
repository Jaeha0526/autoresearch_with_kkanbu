#!/usr/bin/env python3
"""deployed_speed_by_inverse_ttc_gate_firing.py

DEPLOYMENT-side reactive-braking diagnostic for a velocity-command navigation policy.
Bins the deployed commanded FORWARD speed by live INVERSE-TTC (rate-of-range-closure /
surface clearance) reconstructed GEOMETRICALLY from a standard V5 evaluator density-sweep
bundle (trajectories.npy + obstacle_positions.npy + commands.npy) -- NO LIDAR / obs needed.
Optionally compares two policy arms (e.g. a softened arm vs its identity control), and
reports the FREQUENCY of gate-firing (inverse-TTC > --gate-centre) states in deployment.

Why inverse-TTC (not raw distance): a clearance/TTC-gated braking lever fires on
closing-speed/clearance, so the honest question "does the deployed policy slow down where
the gate had to fire?" must be conditioned on inverse-TTC, not distance. The existing
closing_speed_profile_by_obstacle_distance.py bins by raw surface distance; this is its
inverse-TTC complement, plus the deployment gate-fire-frequency report.

Forward-speed sign is AUTO-DETECTED: some evaluators log cmd_vx negated w.r.t. forward
motion. The tool correlates cmd channel 0 with realized world speed and flips so that
"forward speed" is positive == moving forward.

INPUT : --eval-dir = a density-sweep dir containing intensity_<d>/ subdirs each with
        trajectories.npy (N,T+1,2), commands.npy (N,T,>=1), obstacle_positions.npy
        (N,M,2 with |coord|>--sentinel = padding), steps_to_goal.npy (N,) [optional;
        restricts to the active pre-goal window, removing post-goal padding].
        --baseline-dir = optional second arm to contrast.
OUTPUT: --output JSON with per-inverse-TTC-bin mean forward speed / counts, and the
        gate-fire fraction + mean forward speed in the gate-fire region, per arm.

Usage:
  python deployed_speed_by_inverse_ttc_gate_firing.py \
      --eval-dir <.../kappa_X/density> [--baseline-dir <.../kappa_1.00/density>] \
      --density 0.16 --gate-centre 5.0 --output out.json [--plot out.png] \
      [--robot-radius 0.3] [--obstacle-radius 0.3] [--ctrl-dt 0.02] [--sentinel 900]

Applicable when: explaining a clearance/inverse-TTC-gated reactive-braking lever on a V5
density-sweep eval bundle, or any "does the deployed policy condition forward speed on live
time-to-collision, and how often does it even enter the gate region?" question. Pair with
gated_label_footprint_by_clearance.py (train-side) and gate_calibration_gap_train_vs_deploy.py.
"""
import argparse, glob, json, os, re
import numpy as np

BINS = np.array([0, 1, 2, 3, 5, 8, 15, 1e9])


def find_density_dir(eval_dir, density):
    for d in sorted(glob.glob(os.path.join(eval_dir, "intensity_*"))):
        m = re.search(r"intensity_(\d+)_(\d+)", os.path.basename(d))
        if m and abs(float(f"{m.group(1)}.{m.group(2)}") - density) < 1e-6:
            return d
    return None


def analyze(ddir, gate, rr, orad, dt, sentinel):
    cmd = np.load(f"{ddir}/commands.npy")
    traj = np.load(f"{ddir}/trajectories.npy")
    obs = np.load(f"{ddir}/obstacle_positions.npy")
    stg_p = f"{ddir}/steps_to_goal.npy"
    stg = np.load(stg_p) if os.path.exists(stg_p) else None
    N, T = cmd.shape[0], cmd.shape[1]
    surf = rr + orad
    # auto-detect forward sign: correlate cmd[:,0] with world speed on a sample
    e0 = 0
    s0 = int(stg[e0]) if stg is not None else T
    s0 = max(2, min(s0, T))
    v0 = (traj[e0, 1:s0+1] - traj[e0, :s0]) / dt
    sp0 = np.linalg.norm(v0, axis=1)
    c = np.corrcoef(cmd[e0, :s0, 0], sp0)[0, 1]
    sign = -1.0 if c < 0 else 1.0
    inv_all, fwd_all = [], []
    for e in range(N):
        s = int(stg[e]) if stg is not None else T
        s = max(1, min(s, T))
        p = traj[e, :s]
        v = (traj[e, 1:s+1] - p) / dt
        ob = obs[e]; ob = ob[np.abs(ob[:, 0]) < sentinel]
        if ob.shape[0] == 0:
            continue
        d = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2)
        ni = np.argmin(d, axis=1); nd = d[np.arange(s), ni]
        clr = np.maximum(nd - surf, 1e-3)
        to = ob[ni] - p; ton = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-9)
        closing = np.sum(v * ton, axis=1)
        inv = np.where(closing > 0, closing / clr, 0.0)
        inv_all.append(inv); fwd_all.append(sign * cmd[e, :s, 0])
    inv = np.concatenate(inv_all); fwd = np.concatenate(fwd_all)
    idx = np.digitize(inv, BINS) - 1
    perbin = {}
    for b in range(len(BINS) - 1):
        m = idx == b
        perbin[str(b)] = None if m.sum() == 0 else {
            "lo": float(BINS[b]), "hi": float(BINS[b+1]), "n": int(m.sum()),
            "frac": float(m.mean()), "mean_fwd_speed": float(fwd[m].mean())}
    hi = inv > gate
    return {"n_active": int(inv.size), "forward_sign": sign,
            "frac_gate_fire": float(hi.mean()),
            "gate_fire_n": int(hi.sum()),
            "gate_fire_mean_fwd": float(fwd[hi].mean()) if hi.sum() else None,
            "perbin": perbin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--baseline-dir", default=None)
    ap.add_argument("--density", type=float, default=0.16)
    ap.add_argument("--gate-centre", type=float, default=5.0)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--sentinel", type=float, default=900.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()

    out = {"density": a.density, "gate_centre": a.gate_centre, "arms": {}}
    for tag, ed in [("candidate", a.eval_dir), ("baseline", a.baseline_dir)]:
        if ed is None:
            continue
        dd = find_density_dir(ed, a.density)
        if dd is None:
            print(f"[warn] no intensity dir for density {a.density} under {ed}")
            continue
        out["arms"][tag] = analyze(dd, a.gate_centre, a.robot_radius,
                                   a.obstacle_radius, a.ctrl_dt, a.sentinel)
    json.dump(out, open(a.output, "w"), indent=2)
    for tag, r in out["arms"].items():
        print(f"[{tag}] frac_gate_fire={r['frac_gate_fire']:.4f} "
              f"gate_fire_mean_fwd={r['gate_fire_mean_fwd']}")

    if a.plot and out["arms"]:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        centers = [(BINS[b] + min(BINS[b+1], 20)) / 2 for b in range(len(BINS)-1)]
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        for tag, r in out["arms"].items():
            ys = [r["perbin"][str(b)]["mean_fwd_speed"] if r["perbin"][str(b)] else np.nan
                  for b in range(len(BINS)-1)]
            ax.plot(centers, ys, "o-", label=tag)
        ax.axvline(a.gate_centre, color="r", ls=":", label=f"gate centre {a.gate_centre}/s")
        ax.set_xlabel("live inverse-TTC bin centre (1/s)")
        ax.set_ylabel("mean commanded forward speed (m/s)")
        ax.legend(); ax.grid(alpha=0.3)
        fig.savefig(a.plot, bbox_inches="tight")


if __name__ == "__main__":
    main()
