#!/usr/bin/env python3
"""failure_mode_reallocation_by_scene_geometry.py — WHERE a knob helps vs hurts.

A net composite (or even a per-density success number) hides whether a behavioral knob
delivers a uniform win or REALLOCATES failure mass — e.g. converting trapping/timeout into
success in open scenes while converting it into collisions where the new behavior runs into
clutter. This tool answers "where in scene-geometry does it actually move things?" for any
A/B navigation comparison on fixed shared layouts (the eval seed fixes goals + obstacles, so
episode index i is the SAME scene across arms).

It produces three things:
  (1) ARM-WIDE dose-response over ALL episodes (not outcome-selected): per arm, median
      hover-fraction, commanded speed, and goal-bearing error — so a behavioral shift can be
      shown to be a population property of the recipe, not an artifact of conditioning on wins.
  (2) LAYOUT-MATCHED outcome-transition matrix arm-a -> arm-b on the SAME scenes
      (success/timeout/collision/fall), showing where each arm's probability mass lands.
  (3) The transition split by LOCAL CORRIDOR CLUTTER along the committed (start->goal) heading
      = obstacles-per-meter within --corridor-width of the straight start->goal segment, banded
      open vs cluttered by the pooled median. This separates "commitment-into-open" (rescue)
      from "commitment-into-clutter" (crash).

Per-episode outcome labels: success (steps_to_goal<ep_len), timeout (no goal, active to end),
collision (early term near an obstacle), fall (early term not near an obstacle).

Input  : --eval-dir holding the arm subdirs, each with
         density/intensity_<d>/{trajectories,commands,goal_positions,obstacle_positions,
         steps_to_goal}.npy. Call once per seed and merge JSON to pool seeds.
Output : --output JSON.

Usage:
  python failure_mode_reallocation_by_scene_geometry.py --eval-dir <seed_dir> \
      --arms c_reward_1,c_reward_10,c_reward_100 --arm-a c_reward_1 --arm-b c_reward_100 \
      --density intensity_0_16 --output realloc.json \
      [--corridor-width 1.0 --hover-thresh 0.1 --robot-radius 0.3 --obstacle-radius 0.3]

Applicable when: a knob shifts behavior and you must know WHERE (in clutter/scene geometry)
it helps vs hurts rather than trusting a net composite — failure-mode reallocation, the
"genuine density-invariant competence vs a knob that just slides/trades the competence
window" question. Cross-paradigm (RL, offline RL, PIL); recurs on any tail-vs-mid tradeoff.
"""
import argparse, json, os
import numpy as np
from collections import Counter


def load(eval_dir, arm, dens, name):
    return np.load(os.path.join(eval_dir, arm, "density", dens, name + ".npy"))


def clean_obs(o):
    o = o[np.isfinite(o).all(1)]
    return o[np.linalg.norm(o, axis=1) < 1e3]


def active_len(tr):
    d = np.linalg.norm(np.diff(tr, axis=1), axis=2)
    m = d > 1e-5
    return np.where(m.any(1), m.shape[1] - np.argmax(m[:, ::-1], axis=1), 0)


def label_arm(eval_dir, arm, dens, ep_len, contact, slack):
    s = load(eval_dir, arm, dens, "steps_to_goal")
    tr = load(eval_dir, arm, dens, "trajectories")
    obs = load(eval_dir, arm, dens, "obstacle_positions")
    al = active_len(tr)
    out = []
    for i in range(len(s)):
        if s[i] < ep_len:
            out.append("success"); continue
        if al[i] >= ep_len - 10:
            out.append("timeout"); continue
        o = clean_obs(obs[i]); last = tr[i, int(al[i])]
        d = np.linalg.norm(o - last, axis=1).min() if len(o) else np.inf
        out.append("collision" if d < contact + slack else "fall")
    return out, tr, al


def arm_kinematics(eval_dir, arm, dens, ep_len, hover_thresh):
    cmd = load(eval_dir, arm, dens, "commands")
    tr = load(eval_dir, arm, dens, "trajectories")
    goal = load(eval_dir, arm, dens, "goal_positions")
    al = active_len(tr); sp = np.linalg.norm(cmd[:, :, :2], axis=2)
    H, M, B = [], [], []
    for i in range(len(cmd)):
        a = min(int(al[i]), cmd.shape[1])
        if a < 5:
            continue
        seg = sp[i, :a]; H.append(np.mean(seg < hover_thresh)); M.append(np.median(seg))
        mv = np.diff(tr[i, :a + 1], axis=0); mm = np.linalg.norm(mv, axis=1) > 1e-4
        if mm.sum() < 3:
            continue
        mv = mv[mm]; pos = tr[i, :a][mm]
        bg = goal[i][None] - pos
        err = np.abs(np.angle(np.exp(1j * (np.arctan2(mv[:, 1], mv[:, 0]) - np.arctan2(bg[:, 1], bg[:, 0])))))
        B.append(np.median(err))
    return {"hover_frac_med": float(np.median(H)), "speed_med": float(np.median(M)),
            "bearerr_deg_med": float(np.degrees(np.median(B)))}


def corridor_clutter(eval_dir, arm, dens, width):
    tr = load(eval_dir, arm, dens, "trajectories")
    goal = load(eval_dir, arm, dens, "goal_positions")
    obs = load(eval_dir, arm, dens, "obstacle_positions")
    clut = np.zeros(len(tr))
    for i in range(len(tr)):
        start = tr[i, 0]; seg = goal[i] - start; L = np.linalg.norm(seg)
        o = clean_obs(obs[i])
        if L < 1e-3 or len(o) == 0:
            continue
        u = seg / L; rel = o - start[None]; proj = rel @ u
        perp = np.linalg.norm(rel - proj[:, None] * u[None], axis=1)
        clut[i] = ((proj > 0) & (proj < L) & (perp < width)).sum() / L
    return clut


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="dir holding arm subdirs (one seed)")
    ap.add_argument("--arms", required=True, help="comma list of arms for the dose-response panel")
    ap.add_argument("--arm-a", required=True, help="source arm of the transition matrix")
    ap.add_argument("--arm-b", required=True, help="target arm of the transition matrix")
    ap.add_argument("--density", default="intensity_0_16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--corridor-width", type=float, default=1.0)
    ap.add_argument("--hover-thresh", type=float, default=0.1)
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--contact-slack", type=float, default=0.25)
    args = ap.parse_args()
    contact = args.robot_radius + args.obstacle_radius

    dose = {a.strip(): arm_kinematics(args.eval_dir, a.strip(), args.density, args.episode_length, args.hover_thresh)
            for a in args.arms.split(",")}

    la, _, _ = label_arm(args.eval_dir, args.arm_a, args.density, args.episode_length, contact, args.contact_slack)
    lb, _, _ = label_arm(args.eval_dir, args.arm_b, args.density, args.episode_length, contact, args.contact_slack)
    clut = corridor_clutter(args.eval_dir, args.arm_a, args.density, args.corridor_width)
    clut_med = float(np.median(clut[clut > 0])) if (clut > 0).any() else 0.0

    trans = Counter()
    band = {"open": Counter(), "clutter": Counter()}
    for i in range(len(la)):
        trans[f"{la[i]}->{lb[i]}"] += 1
        b = "clutter" if clut[i] > clut_med else "open"
        band[b][f"{la[i]}->{lb[i]}"] += 1

    res = {
        "arm_a": args.arm_a, "arm_b": args.arm_b, "density": args.density,
        "corridor_width_m": args.corridor_width, "clutter_median_obst_per_m": clut_med,
        "arm_wide_dose_response": dose,
        "transition_matrix_all": dict(trans),
        "transition_matrix_open": dict(band["open"]),
        "transition_matrix_clutter": dict(band["clutter"]),
    }
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
