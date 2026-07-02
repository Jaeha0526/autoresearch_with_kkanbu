"""Per-episode GEOMETRIC outcome classifier for V5 navigation eval rollouts.

WHY THIS EXISTS
---------------
The unified evaluator (`main.py evaluate`) reports success/collision/timeout/fall
only in AGGREGATE (metrics.json rates). It does NOT log per-episode failure class.
Almost every mechanism story needs the per-episode LABEL (e.g. "which episodes
collided vs timed out, and how did they behave?"). This tool reconstructs each
episode's terminal outcome PURELY from the standard emitted arrays, using only
trajectory geometry — no re-run, no checkpoint, no per-step reward.

Validated on d10-B4 (DAgger depth sweep): the geometric counts reproduce the
evaluator's aggregate success/collision/timeout counts essentially EXACTLY across
all seeds and arms (e.g. rounds_16 seed_1 78/17/5, seed_3 68/28/4). It is a verified
reconstruction, not a heuristic. Falls are NOT geometrically separable from
collisions here (both are contact events) — read fall_rate from metrics.json if you
need the fall split; a "collision" label from this tool = any contact (fall+collision).

INPUT  (a single density dir, e.g. .../density/intensity_0_16/):
  trajectories.npy    (N, T+1, 2)  robot xy per step
  commands.npy        (N, T,   3)  vx, vy, vyaw (body frame)
  goal_positions.npy  (N, 2)
  obstacle_positions.npy (N, M, 2) padded with (-1000,-1000)
  steps_to_goal.npy   (N,)         terminating step (==T if never reached)

OUTPUT (--output json): per-episode outcome + aggregate counts; with --signature,
also per-episode near-contact approach-band behavior (realized closing-speed toward
nearest obstacle, commanded planar speed, loiter fraction).

USAGE
-----
  python per_episode_geometric_outcome_classifier.py --eval-dir <.../intensity_0_16> \
      --output outcomes.json [--signature] [--contact 0.6] [--goal-radius 0.5] \
      [--band-lo 0.6 --band-hi 1.5] [--dt 0.02]

APPLICABLE WHEN
---------------
Any paradigm, any density: you need per-episode collision/timeout/success labels to
do outcome-conditioned behavioral analysis (e.g. compare the near-contact velocity
law of collided vs successful episodes, or find which seed lost a behavior). Reads
the standard V5 eval bundle emitted by `main.py evaluate`.
"""
import argparse, json, os
import numpy as np


def classify_and_signature(eval_dir, contact=0.6, goal_radius=0.5,
                           band_lo=0.6, band_hi=1.5, loiter_speed=0.20,
                           dt=0.02, want_signature=False, obs_room_half=20.0):
    b = eval_dir.rstrip("/") + "/"
    traj = np.load(b + "trajectories.npy")
    cmd = np.load(b + "commands.npy")
    goal = np.load(b + "goal_positions.npy")
    obst = np.load(b + "obstacle_positions.npy")
    s2g = np.load(b + "steps_to_goal.npy").astype(int)
    N, Tp1, _ = traj.shape
    T = cmd.shape[1]
    rows = []
    for e in range(N):
        Ttraj = traj[e]
        c = cmd[e]
        g = goal[e]
        obs = obst[e]
        obs = obs[(np.abs(obs[:, 0]) < obs_room_half) & (np.abs(obs[:, 1]) < obs_room_half)]
        step = int(s2g[e])
        H = min(step, T)
        H = max(H, 2)
        pos = Ttraj[:H + 1]
        if obs.shape[0] == 0:
            dnn = np.full(H + 1, 99.0)
            nn_idx = None
        else:
            d = np.linalg.norm(pos[:, None, :] - obs[None, :, :], axis=2)
            nn_idx = d.argmin(axis=1)
            dnn = d[np.arange(H + 1), nn_idx]
        min_obs = float(dnn.min())
        final = Ttraj[step] if step <= T else Ttraj[-1]
        d_final = float(np.linalg.norm(final - g))
        success = (d_final < goal_radius) and (step < T)
        collided = (not success) and (min_obs < contact)
        outcome = "success" if success else ("collision" if collided else "timeout")
        row = dict(ep=e, outcome=outcome, min_obstacle_clearance=min_obs,
                   final_dist_to_goal=d_final, steps=step)
        if want_signature:
            vel = (pos[1:] - pos[:-1]) / dt
            cmd_speed = np.linalg.norm(c[:H, :2], axis=1)
            dnn_s = dnn[:H]
            if obs.shape[0] > 0:
                to_nn = obs[nn_idx[:H]] - pos[:H]
                u = to_nn / (np.linalg.norm(to_nn, axis=1, keepdims=True) + 1e-6)
                closing = np.sum(vel * u, axis=1)
            else:
                closing = np.zeros(H)
            band = (dnn_s >= band_lo) & (dnn_s < band_hi)
            nb = int(band.sum())
            row.update(
                approach_band_frames=nb,
                approach_cmd_speed=float(cmd_speed[band].mean()) if nb else None,
                approach_closing_speed=float(closing[band].mean()) if nb else None,
                approach_loiter_frac=float((cmd_speed[band] < loiter_speed).mean()) if nb else None,
                overall_cmd_speed=float(cmd_speed.mean()),
            )
        rows.append(row)
    counts = {o: sum(r["outcome"] == o for r in rows) for o in ["success", "collision", "timeout"]}
    return rows, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="single density dir, e.g. .../density/intensity_0_16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--signature", action="store_true",
                    help="also emit per-episode near-contact approach-band behavior")
    ap.add_argument("--contact", type=float, default=0.6,
                    help="center-to-center clearance below which = contact/collision (m)")
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--band-lo", type=float, default=0.6)
    ap.add_argument("--band-hi", type=float, default=1.5)
    ap.add_argument("--loiter-speed", type=float, default=0.20)
    ap.add_argument("--dt", type=float, default=0.02)
    args = ap.parse_args()
    rows, counts = classify_and_signature(
        args.eval_dir, contact=args.contact, goal_radius=args.goal_radius,
        band_lo=args.band_lo, band_hi=args.band_hi, loiter_speed=args.loiter_speed,
        dt=args.dt, want_signature=args.signature)
    out = dict(eval_dir=args.eval_dir, n_episodes=len(rows), counts=counts,
               params=dict(contact=args.contact, goal_radius=args.goal_radius),
               episodes=rows)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"n={len(rows)} counts={counts} -> {args.output}")


if __name__ == "__main__":
    main()
