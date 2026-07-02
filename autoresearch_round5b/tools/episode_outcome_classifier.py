#!/usr/bin/env python
"""episode_outcome_classifier.py — reconstruct PER-EPISODE outcome labels for a V5 six-density
eval dir (the `intensity_*/` `.npy` arrays). The evaluator only persists AGGREGATE per-density
success/collision/timeout/fall RATES; many mechanism analyses need which EPISODES are which so they
can slice behavior (trajectories/commands) by outcome. This tool reconstructs the labels from
geometry and self-validates against the evaluator's aggregate rates in each density's metrics.json.

Label rule (per episode):
  success   = steps_to_goal < success_sentinel (default 3000; the evaluator writes 3000 when the
              goal was never reached)
  else: termination step = last trajectory index that still moves (freeze point)
  timeout   = froze at >= (episode_length - 10)
  collision = early termination AND surface clearance in the last `contact_window` steps < `contact_thresh`
  fall      = early termination with clear space around the robot (no body contact) -> locomotion/gait failure

Surface clearance = min_over_active_obstacles ||robot - obstacle|| - (robot_radius + obstacle_radius).
Active obstacles filtered by |coord| < pad_abs (padding sentinel; V5 pads at +-1000).

Output JSON: per density the reconstructed counts, the evaluator's rates, a match flag, and the
per-episode records (index, label, term_step, min_clearance_overall, clearance_at_term).

Validated on d06-B2 (17/18 density cells exact vs the evaluator, 1 off-by-one).
"""
import argparse, json, os, numpy as np

def clearance_series(pos, obs, pad_abs, r_sum):
    real = obs[(np.abs(obs[:, 0]) < pad_abs) & (np.abs(obs[:, 1]) < pad_abs)]
    if real.shape[0] == 0:
        return np.full(pos.shape[0], np.inf)
    return np.linalg.norm(pos[:, None, :] - real[None, :, :], axis=2).min(axis=1) - r_sum

def classify_density(dpath, a):
    traj = np.load(f"{dpath}/trajectories.npy")
    obs = np.load(f"{dpath}/obstacle_positions.npy")
    stg = np.load(f"{dpath}/steps_to_goal.npy")
    r_sum = a.robot_radius + a.obstacle_radius
    recs = []
    for i in range(traj.shape[0]):
        mv = np.linalg.norm(np.diff(traj[i], axis=0), axis=1)
        nz = np.where(mv > a.move_eps)[0]
        term = int(nz[-1]) if len(nz) else 0
        clr = clearance_series(traj[i, :term + 1], obs[i], a.pad_abs, r_sum) if term > 0 \
            else clearance_series(traj[i], obs[i], a.pad_abs, r_sum)
        clr_end = float(clr[max(0, term - a.contact_window):term + 1].min())
        if stg[i] < a.success_sentinel:
            lab = "success"
        elif term >= a.episode_length - 10:
            lab = "timeout"
        elif clr_end < a.contact_thresh:
            lab = "collision"
        else:
            lab = "fall"
        recs.append(dict(idx=i, label=lab, term_step=term,
                         min_clearance=float(clr.min()), clearance_at_term=clr_end))
    return recs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help=".../eval/seed_X/density (contains intensity_*/)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--success-sentinel", type=float, default=3000.0)
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--contact-thresh", type=float, default=0.05, help="surface clearance (m) below which = body contact")
    ap.add_argument("--contact-window", type=int, default=15, help="steps before termination to check for contact")
    ap.add_argument("--move-eps", type=float, default=1e-4)
    ap.add_argument("--pad-abs", type=float, default=100.0, help="|coord|>=pad_abs treated as padded obstacle")
    a = ap.parse_args()

    dens = sorted(d for d in os.listdir(a.eval_dir) if d.startswith("intensity_"))
    out = {}
    print(f"{'density':>12}  recon(succ/coll/to/fall)  |  eval(succ/coll/to/fall)  match")
    for d in dens:
        dpath = os.path.join(a.eval_dir, d)
        if not os.path.exists(f"{dpath}/trajectories.npy"):
            print(f"{d:>12}  SKIP (no trajectories.npy)"); continue
        recs = classify_density(dpath, a)
        c = {k: sum(1 for r in recs if r["label"] == k) for k in ["success", "collision", "timeout", "fall"]}
        ev = None; match = None
        mp = f"{dpath}/metrics.json"
        if os.path.exists(mp):
            m = json.load(open(mp))["metrics"]; n = len(recs)
            ev = {k: m[f"{k}_rate"] * 100 for k in ["success", "collision", "timeout", "fall"]}
            match = all(abs(c[k] / n * 100 - ev[k]) <= 1.5 for k in ev)
        out[d] = dict(counts=c, eval_rates=ev, match=match, records=recs)
        evs = "  ".join(f"{ev[k]:2.0f}" for k in ["success","collision","timeout","fall"]) if ev else "n/a"
        print(f"{d:>12}  {c['success']:3d}/{c['collision']:2d}/{c['timeout']:2d}/{c['fall']:2d}"
              f"         |  {evs}   {match}")
    json.dump(out, open(a.output, "w"), indent=2)
    print("saved", a.output)

if __name__ == "__main__":
    main()
