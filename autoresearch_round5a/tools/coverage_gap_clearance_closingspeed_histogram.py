"""Training-vs-eval density COVERAGE-GAP histogram in (clearance, closing-speed) space.

WHY THIS EXISTS
---------------
Many R5 hypotheses are coverage-vs-invariance questions: "does the policy fail at the
hard density because the deciding STATES were never in its training visitation, or
because it has a genuine competence gap?" This tool visualizes exactly that. For each
supplied eval dir it pools near-contact frames from the emitted rollouts and builds a
2D histogram over (center-to-center clearance to nearest obstacle, realized closing-
speed toward that obstacle). Comparing a low-density dir (proxy for the training
distribution, if rollouts are pinned there) against a high-density dir exposes whether
the low-clearance/high-closing TAIL regime that decides collisions is visited during
training at all.

On d10-B4: the tail regime (clearance<0.8 & closing>0.22) was 0.34% of frames at
delta=0.16 and only 0.18% at the delta=0.04 training density — the DAgger student
essentially never trains on the states that decide the hard-density tail, which is why
deeper correction (more re-visits of delta=0.04 states) does not buy tail competence.

Distinct from velocity_field_decomposition_by_distance.py (which bins realized velocity
/ heading-entropy by distance-TO-GOAL): this one is obstacle-frame near-contact
geometry, not goal-pursuit coherence.

INPUT: one or more single-density eval dirs (each with trajectories.npy, commands.npy,
obstacle_positions.npy). OUTPUT: json with per-dir tail-regime visitation fraction +
an optional multi-panel 2D histogram png.

USAGE
-----
  python coverage_gap_clearance_closingspeed_histogram.py \
      --eval-dirs '<.../intensity_0_04>,<.../intensity_0_16>' \
      --labels 'd0.04(train),d0.16(eval)' \
      --output coverage.json [--plot coverage.png] \
      [--tail-clearance 0.8 --tail-closing 0.22] [--max-clearance 2.0] [--dt 0.02]

APPLICABLE WHEN
---------------
Any stream where you suspect a hard-density failure is a state-visitation coverage gap
rather than a competence gap (DAgger/BC distillation, single-density training, offline
RL with a narrow dataset). Reads the standard V5 eval bundle.
"""
import argparse, json
import numpy as np


def near_contact_frames(eval_dir, max_clearance=2.0, dt=0.02, obs_room_half=20.0):
    b = eval_dir.rstrip("/") + "/"
    traj = np.load(b + "trajectories.npy")
    cmd = np.load(b + "commands.npy")
    obst = np.load(b + "obstacle_positions.npy")
    T = cmd.shape[1]
    recs = []
    for e in range(traj.shape[0]):
        Tt = traj[e]
        obs = obst[e]
        obs = obs[(np.abs(obs[:, 0]) < obs_room_half) & (np.abs(obs[:, 1]) < obs_room_half)]
        if obs.shape[0] == 0:
            continue
        pos = Tt[:T + 1]
        d = np.linalg.norm(pos[:, None, :] - obs[None, :, :], axis=2)
        nn = d.argmin(axis=1)
        dnn = d[np.arange(T + 1), nn]
        vel = (pos[1:] - pos[:-1]) / dt
        to_nn = obs[nn[:T]] - pos[:T]
        u = to_nn / (np.linalg.norm(to_nn, axis=1, keepdims=True) + 1e-6)
        closing = np.sum(vel * u, axis=1)
        cl = dnn[:T]
        m = cl < max_clearance
        recs.append(np.stack([cl[m], closing[m]], axis=1))
    return np.concatenate(recs, axis=0) if recs else np.zeros((0, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", required=True, help="comma-separated single-density eval dirs")
    ap.add_argument("--labels", default=None, help="comma-separated labels (default = dirs)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--tail-clearance", type=float, default=0.8)
    ap.add_argument("--tail-closing", type=float, default=0.22)
    ap.add_argument("--max-clearance", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=0.02)
    args = ap.parse_args()
    dirs = [d for d in args.eval_dirs.split(",") if d]
    labels = args.labels.split(",") if args.labels else dirs
    summary = {}
    frames = {}
    for lab, d in zip(labels, dirs):
        a = near_contact_frames(d, max_clearance=args.max_clearance, dt=args.dt)
        frames[lab] = a
        tail = float(((a[:, 0] < args.tail_clearance) & (a[:, 1] > args.tail_closing)).mean()) if a.size else float("nan")
        summary[lab] = dict(eval_dir=d, n_near_contact_frames=int(a.shape[0]), tail_regime_fraction=tail)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=1)
    for lab, s in summary.items():
        print(f"{lab}: tail_regime_frac={s['tail_regime_fraction']:.4f} (n_frames={s['n_near_contact_frames']})")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(dirs)
        fig, ax = plt.subplots(1, n, figsize=(5 * n, 6), squeeze=False)
        for k, lab in enumerate(labels):
            a = frames[lab]
            ax[0][k].hist2d(a[:, 0], a[:, 1],
                            bins=[np.linspace(0.3, args.max_clearance, 30), np.linspace(-0.5, 1.2, 30)],
                            cmap="viridis", density=True)
            ax[0][k].axvline(args.tail_clearance, color="r", ls="--", lw=1)
            ax[0][k].axhline(args.tail_closing, color="r", ls="--", lw=1)
            ax[0][k].set_title(f"{lab}\ntail-frac={summary[lab]['tail_regime_fraction']:.4f}")
            ax[0][k].set_xlabel("center-to-center clearance (m)")
            ax[0][k].set_ylabel("realized closing speed (m/s)")
        plt.tight_layout()
        plt.savefig(args.plot, dpi=100)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
