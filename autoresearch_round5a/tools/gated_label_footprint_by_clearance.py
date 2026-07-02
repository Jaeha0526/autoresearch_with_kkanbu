#!/usr/bin/env python3
"""gated_label_footprint_by_clearance.py

TRAIN-side footprint diagnostic for a clearance / inverse-TTC -GATED BC-LABEL relabel
lever (e.g. d11-B3 vx_relabel). Loads the real DAgger/BC buffer (.npz with obs + teacher
labels), applies the experiment's own immutable relabel gate, and measures the
softened-minus-identity LABEL delta as a function of TRUE surface clearance.

THE KEY MOVE (why this is worth a standing tool): a smooth (sigmoid) gate is > 0
everywhere, so a naive "frac_softened" counts ANY forward state as softened and badly
OVERSTATES the lever's footprint (d11-B3: reported 0.537, real non-trivial footprint
0.0031). This tool separates that BOOKKEEPING artifact from the NON-TRIVIAL footprint
(|label delta| above --nontrivial-thresh) and reports WHERE the real softening mass lives
by clearance bin -- the difference between "the lever does work" and "the lever is a
near-identity transform the network learns away". Run this before believing any soft-gated
label/reward lever is mechanistically active.

Buffer contract : --buffer = .npz with `obs` (N, obs_dim) and `lab` (N, action_dim)
                  teacher labels in [-1,1]. LIDAR block assumed at obs[:, goal:goal+beams]
                  (raw distance in [0,1], 0=close 1=far), * --max-lidar-range = metres.
Gate contract   : --relabel-module exposes `relabel_vx(obs, lab, kappa, max_velocity, ...)`
                  -> (lab_new, factor) and `inverse_ttc_from_obs(obs, vx_mps, vy_mps, ...)`.
                  (Default points at navigation.training.dagger_distill.vx_relabel.)

INPUT : --buffer, --relabel-module, --kappa, geometry/obs-layout args.
OUTPUT: --output JSON with frac_gate_open (artifact) vs frac_nontrivial (real), and per
        clearance bin: %buffer, non-trivial-soft fraction, mean|label-delta| (m/s), share
        of total softening mass, mean inverse-TTC.

Usage:
  PYTHONPATH=<worktree>/src python gated_label_footprint_by_clearance.py \
      --buffer <.../dagger_buffer.npz> --kappa 0.85 \
      --max-velocity 1.5,0.8,1.2 --output footprint.json [--plot footprint.png] \
      [--relabel-module navigation.training.dagger_distill.vx_relabel] \
      [--goal-dim 2 --num-beams 64 --max-lidar-range 10 --robot-radius 0.3] \
      [--nontrivial-thresh 0.02] [--action-channel 0]

Applicable when: validating whether a soft-gated BC-LABEL (or reward) relabel lever
actually perturbs the training target where it claims to, vs being a near-identity
transform inflated by a sigmoid-never-zero "frac_softened". Pair with
deployed_speed_by_inverse_ttc_gate_firing.py and gate_calibration_gap_train_vs_deploy.py.
"""
import argparse, importlib, json
import numpy as np

CBINS = np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0, 10.0, 1e9])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--relabel-module", default="navigation.training.dagger_distill.vx_relabel")
    ap.add_argument("--kappa", type=float, default=0.85)
    ap.add_argument("--max-velocity", default="1.5,0.8,1.2")
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--max-lidar-range", type=float, default=10.0)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--action-channel", type=int, default=0)
    ap.add_argument("--nontrivial-thresh", type=float, default=0.02,
                    help="|label delta| in ACTION UNITS above which softening is 'non-trivial'")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()

    import jax.numpy as jnp
    mod = importlib.import_module(a.relabel_module)
    maxv = [float(x) for x in a.max_velocity.split(",")]
    z = np.load(a.buffer)
    obs, lab = z["obs"], z["lab"]
    ch = a.action_channel

    lab_new, factor = mod.relabel_vx(jnp.asarray(obs), jnp.asarray(lab), a.kappa, maxv)
    factor = np.asarray(factor)
    inv_ttc = np.asarray(mod.inverse_ttc_from_obs(
        jnp.asarray(obs), jnp.asarray(lab[:, 0] * maxv[0]), jnp.asarray(lab[:, 1] * maxv[1])))

    act = lab[:, ch]
    dlab = act * (factor - 1.0)               # action units
    dlab_mps = dlab * maxv[ch]
    lidar = obs[:, a.goal_dim:a.goal_dim + a.num_beams] * a.max_lidar_range
    clr = np.maximum(lidar.min(axis=1) - a.robot_radius, 0.0)
    nontriv = np.abs(dlab) > a.nontrivial_thresh
    gate_open = factor < 0.999
    tot_abs = np.abs(dlab).sum() + 1e-9

    res = {"N": int(obs.shape[0]), "kappa": a.kappa,
           "frac_gate_open_ARTIFACT": float(gate_open.mean()),
           "frac_nontrivial_REAL": float(nontriv.mean()), "bins": {}}
    idx = np.digitize(clr, CBINS) - 1
    for b in range(len(CBINS) - 1):
        m = idx == b; n = int(m.sum())
        if n == 0:
            res["bins"][str(b)] = {"lo": float(CBINS[b]), "hi": float(CBINS[b+1]), "n": 0}; continue
        res["bins"][str(b)] = {
            "lo": float(CBINS[b]), "hi": float(CBINS[b+1]), "n": n,
            "frac_of_buffer": float(m.mean()),
            "frac_nontriv_soft": float(nontriv[m].mean()),
            "mean_abs_delta_mps": float(np.abs(dlab_mps[m]).mean()),
            "share_of_total_softening": float(np.abs(dlab[m]).sum() / tot_abs),
            "mean_inv_ttc": float(inv_ttc[m].mean())}
    json.dump(res, open(a.output, "w"), indent=2)
    print(f"N={res['N']}  frac_gate_open(ARTIFACT)={res['frac_gate_open_ARTIFACT']:.4f}  "
          f"frac_nontrivial(REAL)={res['frac_nontrivial_REAL']:.4f}")
    for b in range(len(CBINS) - 1):
        e = res["bins"][str(b)]
        if e.get("n", 0) == 0:
            continue
        print(f"  clr[{e['lo']:.1f},{min(e['hi'],10):.1f}) %buf={100*e['frac_of_buffer']:5.2f} "
              f"nontriv%={100*e['frac_nontriv_soft']:5.1f} mean|d|={e['mean_abs_delta_mps']:.4f}m/s "
              f"share={100*e['share_of_total_softening']:5.1f}% invTTC={e['mean_inv_ttc']:.2f}")

    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        labels = [f"[{CBINS[b]:.1f},{min(CBINS[b+1],10):.0f})" for b in range(len(CBINS)-1)]
        shares = [100 * (res["bins"][str(b)].get("share_of_total_softening", 0) or 0) for b in range(len(CBINS)-1)]
        bufpct = [100 * (res["bins"][str(b)].get("frac_of_buffer", 0) or 0) for b in range(len(CBINS)-1)]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        ax.bar(x - 0.2, bufpct, 0.4, label="% of buffer states", color="tab:gray")
        ax.bar(x + 0.2, shares, 0.4, label="% of total softening mass", color="tab:orange")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30)
        ax.set_xlabel("true surface clearance to nearest obstacle (m)")
        ax.set_ylabel("percent"); ax.legend(); ax.grid(alpha=0.3, axis="y")
        fig.savefig(a.plot, bbox_inches="tight")


if __name__ == "__main__":
    main()
