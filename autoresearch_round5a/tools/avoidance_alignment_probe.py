"""avoidance_alignment_probe.py — turn-rate-vs-nearest-obstacle-anti-bearing alignment, binned by clutter.

For a velocity-command nav policy's saved eval rollouts, answers: does the commanded avoidance channel
(default vyaw = turn rate; the lateral channel that carries avoidance when vy~=0) actually point AWAY
from the nearest obstacle, and does that avoidance DEGRADE as multiple obstacles compete for "nearest"?
The clutter-conditioned degradation is the behavioral fingerprint of a permutation/cardinality-invariant
encoder (e.g. a max/mean-pooling set head) that keeps the minimum-range VALUE but discards WHICH bearing
it came from — so under cardinality stress it cannot resolve which way to turn.

Geometry is reconstructed from the saved bundle (no LIDAR obs / yaw needed): heading from trajectory
motion direction (valid when the strafe channel ~0); nearest-obstacle bearing beta from obstacle world
positions. Avoidance alignment = -sign(beta)*sign(cmd[channel]) in {-1,+1} (+1 = turns away, -1 = toward),
over ahead-and-near steps (nearest surface clearance < --near-m, |bearing| < --cone-deg). Binned by the
count of competing near-ahead obstacles (clearance < --clutter-m, in cone): 1, 2, 3+.

NOTE: this is a FREE-RUNNING-ROLLOUT probe — a clutter-conditioned alignment gap between two arms is
SELECTION-confoundable (each arm visits its own states). To convert a behavioral gap into a mechanistic
control verdict, follow up with `matched_state_counterfactual.py` (runs both heads on identical logged
states). Complements `command_responsiveness_probe.py` (||Δcmd|| slope) and
`braking_curve_and_speed_floor_probe.py` (speed floor) — this one is the DIRECTIONAL/steering axis.

Input  : density-sweep eval dir <eval-dir>/intensity_<DEN>/{commands,trajectories,obstacle_positions}.npy
Output : JSON with per-density alignment, vyaw-vs-(-beta) correlation, and alignment-by-clutter-bucket.

Usage:
  python avoidance_alignment_probe.py --eval-dir <.../arm/seed_N/density> \
      --densities 0_04,0_16 --action-channel 2 --output align.json \
      [--near-m 1.0] [--cone-deg 60] [--clutter-m 1.5] [--robot-radius 0.3] [--obstacle-radius 0.3]

Applicable when: explaining a collision-dominated / OOD-tail-localized success deficit in a velocity nav
arm where you suspect the policy's AVOIDANCE STEERING (not its speed) degrades under obstacle clutter —
e.g. set/PointNet pooling heads vs fixed-order encoders. Promoted from d06-B1 (corrected_turn1_steering.py).
"""
import argparse, json, os
import numpy as np

MOVE_EPS = 1e-3


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def analyze(eval_dir, den, ch, near_m, cone_deg, clutter_m, robot_r, obst_r):
    d = os.path.join(eval_dir, f"intensity_{den}")
    cmd = np.load(os.path.join(d, "commands.npy"))
    traj = np.load(os.path.join(d, "trajectories.npy"))
    obst = np.load(os.path.join(d, "obstacle_positions.npy"))
    cone = np.deg2rad(cone_deg)
    E, T, _ = cmd.shape
    align, beta_list, act_list = [], [], []
    abuck = {1: [], 2: [], 3: []}
    for e in range(E):
        mv = np.linalg.norm(np.diff(traj[e, :T + 1, :2], axis=0), axis=1)
        live = np.where(mv > MOVE_EPS)[0]
        if len(live) < 2:
            continue
        last = live[-1] + 1
        ob = obst[e]; ob = ob[np.abs(ob).max(1) < 900]
        if len(ob) == 0:
            continue
        p = traj[e, :last, :2]
        dxy = np.diff(traj[e, :last + 1, :2], axis=0)
        theta = np.arctan2(dxy[:, 1], dxy[:, 0])
        act = cmd[e, :last, ch]
        n = min(len(p), len(theta), len(act))
        p, theta, act = p[:n], theta[:n], act[:n]
        rel = ob[None] - p[:, None]
        dist = np.linalg.norm(rel, axis=2)
        clear = dist - robot_r - obst_r
        bear = wrap(np.arctan2(rel[:, :, 1], rel[:, :, 0]) - theta[:, None])
        ni = np.argmin(dist, axis=1); rows = np.arange(n)
        nclear, nbear = clear[rows, ni], bear[rows, ni]
        ahead = (nclear < near_m) & (np.abs(nbear) < cone) & (np.abs(nbear) > 1e-3)
        if ahead.sum():
            a = -np.sign(nbear[ahead]) * np.sign(act[ahead])
            align.append(a); beta_list.append(nbear[ahead]); act_list.append(act[ahead])
            cnt = ((clear < clutter_m) & (np.abs(bear) < cone)).sum(1)[ahead]
            for cc, av in zip(cnt, a):
                abuck[3 if cc >= 3 else max(int(cc), 1)].append(av)
    align = np.concatenate(align) if align else np.array([])
    beta = np.concatenate(beta_list) if beta_list else np.array([])
    act = np.concatenate(act_list) if act_list else np.array([])
    corr = float(np.corrcoef(act, -beta)[0, 1]) if len(beta) > 5 else float("nan")
    return {
        "den": den, "action_channel": ch, "n_ahead_near": int(align.size),
        "avoid_alignment_mean": float(align.mean()) if align.size else float("nan"),
        "act_vs_negbeta_corr": corr,
        "alignment_by_clutter": {str(k): {"n": len(v),
            "align_mean": float(np.mean(v)) if v else float("nan")} for k, v in abuck.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="<.../arm/seed_N/density> (holds intensity_<DEN>/)")
    ap.add_argument("--densities", default="0_04,0_16")
    ap.add_argument("--action-channel", type=int, default=2, help="0=vx 1=vy 2=vyaw (avoidance=turn)")
    ap.add_argument("--near-m", type=float, default=1.0)
    ap.add_argument("--cone-deg", type=float, default=60.0)
    ap.add_argument("--clutter-m", type=float, default=1.5)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    res = {den: analyze(a.eval_dir, den, a.action_channel, a.near_m, a.cone_deg, a.clutter_m,
                        a.robot_radius, a.obstacle_radius) for den in a.densities.split(",")}
    with open(a.output, "w") as f:
        json.dump(res, f, indent=2)
    for den, r in res.items():
        print(f"\n=== den {den} ch{a.action_channel} (n_ahead_near={r['n_ahead_near']}) ===")
        print(f"  avoid_alignment={r['avoid_alignment_mean']:.3f}  act~-beta corr={r['act_vs_negbeta_corr']:.3f}")
        for k in ["1", "2", "3"]:
            c = r["alignment_by_clutter"][k]
            print(f"    clutter {'3+' if k=='3' else k}: n={c['n']:6d}  align={c['align_mean']:.3f}")
    print(f"\njson -> {a.output}")


if __name__ == "__main__":
    main()
