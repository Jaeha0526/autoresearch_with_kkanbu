"""failure_closest_approach_by_outcome.py — mechanism fork for a density-cliff.

For a single density's saved eval rollouts, computes each episode's CLOSEST APPROACH
to the goal (min distance-to-goal over the trajectory) and splits episodes into
success / collision / timeout, then summarizes the closest-approach distribution per
outcome. When a reference capture radius is supplied, reports the fraction of failure
(collision) episodes that got INSIDE that radius before dying.

This answers the recurring fork that separates a recipe property from an artifact when
attributing a high-density (e.g. delta=0.16) cliff to a mechanism:
  * failures crash NEAR the goal (closest approach small, mostly inside the capture
    radius)  => CLUTTER / COMMITMENT failure (reaches the goal region, dies on the
    cluttered final approach);
  * failures stall/crash FAR from the goal (closest approach large, outside the radius)
    => MYOPIA / VALUE-REACH failure (never closes on the goal).

Outcome split:
  success   : steps_to_goal < ep_len-1 (reached the goal)
  collision : did not reach AND the trajectory froze early (last step with motion
              < ep_len-5) — a terminating crash
  timeout   : did not reach AND kept moving the full episode
Validate the collision/timeout split against the eval metrics.json collision_rate /
timeout_rate; the early-freeze heuristic is unreliable for slow-hover *degraded*
policies (it can over-count collisions there), but the CLOSEST-APPROACH geometry it
reports is label-INDEPENDENT and is the load-bearing signal.

Input  : a single density eval directory containing
           trajectories.npy (N, ep_len+1, >=2), goal_positions.npy (N, >=2),
           steps_to_goal.npy (N,)  [commands.npy optional, unused here]
         (the per-density `intensity_0_XX/` dir written by evaluator.py).
Output : JSON with per-outcome closest-approach stats + (optional) inside-radius fraction.

Usage:
  python failure_closest_approach_by_outcome.py \
      --eval-dir <.../eval/seed_2/density/intensity_0_16> \
      --output <out.json> [--capture-radius 15.9] [--move-eps 1e-3] [--ep-len 3000]
"""
import argparse, json, os
import numpy as np


def analyze(eval_dir, capture_radius=None, move_eps=1e-3, ep_len=3000):
    traj = np.load(os.path.join(eval_dir, "trajectories.npy"))
    goals = np.load(os.path.join(eval_dir, "goal_positions.npy"))
    stg = np.load(os.path.join(eval_dir, "steps_to_goal.npy"))
    n = traj.shape[0]
    closest = np.full(n, np.nan)
    outcome = np.array(["?"] * n, dtype=object)
    for ei in range(n):
        pos = traj[ei, :ep_len + 1, :2]
        g = goals[ei, :2]
        rem = np.linalg.norm(g[None, :] - pos, axis=1)
        closest[ei] = float(rem.min())
        if stg[ei] < ep_len - 1:
            outcome[ei] = "success"
        else:
            step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
            moving = np.where(step > move_eps)[0]
            last_move = moving[-1] if len(moving) else 0
            outcome[ei] = "collision" if last_move < ep_len - 5 else "timeout"

    def stats(mask):
        a = closest[mask]
        if not len(a):
            return {"n": 0}
        d = {"n": int(len(a)), "median": float(np.median(a)),
             "mean": float(np.mean(a)),
             "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75))}
        if capture_radius is not None:
            d["frac_inside_capture_radius"] = float((a < capture_radius).mean())
        return d

    res = {"eval_dir": eval_dir, "n_episodes": int(n),
           "capture_radius": capture_radius,
           "counts": {o: int((outcome == o).sum()) for o in ["success", "collision", "timeout"]},
           "closest_approach": {o: stats(outcome == o) for o in ["success", "collision", "timeout"]}}
    cC = closest[outcome == "collision"]
    if len(cC) and capture_radius is not None:
        res["verdict_hint"] = ("clutter/commitment (failures near goal)"
                               if (cC < capture_radius).mean() >= 0.5
                               else "myopia/value-reach (failures far from goal)")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="single density eval dir (contains trajectories/goal_positions/steps_to_goal .npy)")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--capture-radius", type=float, default=None,
                    help="reference capture radius (m) for the inside/outside failure split")
    ap.add_argument("--move-eps", type=float, default=1e-3,
                    help="per-step displacement below which the robot is 'frozen' (collision detection)")
    ap.add_argument("--ep-len", type=int, default=3000, help="episode length in steps")
    a = ap.parse_args()
    res = analyze(a.eval_dir, a.capture_radius, a.move_eps, a.ep_len)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
