#!/usr/bin/env python3
"""paired_episode_kinematic_contrast.py — same-layout converted-episode mechanism probe.

For two navigation eval ARMS whose episodes share fixed layouts (the eval seed fixes
goals + obstacles, so episode index i is the SAME scene across arms), this isolates the
kinematic mechanism on exactly the episodes that CHANGED OUTCOME between the two arms
(e.g. timeout under arm-a -> success under arm-b). Net composite hides this; the paired
contrast shows what the behavioral change actually IS.

Per-episode outcome is labeled from the standard eval npy layout:
  success   : steps_to_goal < episode_length
  timeout   : did not reach goal AND trajectory active to the end (trapped / hovering)
  collision : early termination near an obstacle (min surface dist < contact + slack)
  fall      : early termination NOT near an obstacle (robot tipped)

On the converted set (--from-outcome under arm-a AND --to-outcome under arm-b) it reports,
over the last --window active steps:
  - heading-misalignment = median |angle(move-direction, bearing-to-goal)|  (rad)
  - commanded planar speed (median)                                          (m/s)
  - hover-fraction = frac of steps with planar speed < --hover-thresh        (indecision)
It also tests the "falls are the same lever's actuation-limit cost" hypothesis: compares
arm-b commanded-speed PEAK in the few steps before termination, fall vs non-fall episodes.

Input  : --eval-dir holding the two arm subdirs, each with
         density/intensity_<d>/{trajectories,commands,goal_positions,obstacle_positions,
         steps_to_goal}.npy  (the main.py-evaluate / six-density-sweep layout).
         Pool seeds by calling once per seed dir and aggregating the JSON.
Output : --output JSON with per-arm outcome counts, converted-set contrast, fall test.

Usage:
  python paired_episode_kinematic_contrast.py --eval-dir <seed_dir> \
      --arm-a c_reward_1 --arm-b c_reward_100 --density intensity_0_16 \
      --output paired.json [--from-outcome timeout --to-outcome success] \
      [--window 120 --hover-thresh 0.1 --robot-radius 0.3 --obstacle-radius 0.3]

Applicable when: ANY A/B navigation comparison on the standard eval npy layout where you
want the kinematic mechanism (heading/speed/hover) of an outcome shift, isolated on the
episodes that flipped and controlled for scene difficulty by same-layout pairing.
Recurs wherever a knob trades trapping/timeout for success (or vice versa).
"""
import argparse, json, os
import numpy as np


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


def heading_misalign(tr, al, goal, win):
    vals = []
    for i in range(len(tr)):
        a = int(al[i])
        if a < 5:
            vals.append(np.nan); continue
        lo = max(1, a - win)
        seg = tr[i, lo:a + 1]; mv = np.diff(seg, axis=0)
        m = np.linalg.norm(mv, axis=1) > 1e-4
        if m.sum() < 3:
            vals.append(np.nan); continue
        mv = mv[m]; pos = seg[:-1][m]
        mvang = np.arctan2(mv[:, 1], mv[:, 0])
        br = goal[i][None] - pos
        err = np.abs(np.angle(np.exp(1j * (mvang - np.arctan2(br[:, 1], br[:, 0])))))
        vals.append(float(np.median(err)))
    return np.array(vals, float)


def speed_envelope(cmd, al, win, hover_thresh):
    sp = np.linalg.norm(cmd[:, :, :2], axis=2)
    med, hov = [], []
    for i in range(len(cmd)):
        a = min(int(al[i]), cmd.shape[1]); lo = max(0, a - win)
        seg = sp[i, lo:a]
        if len(seg) < 3:
            med.append(np.nan); hov.append(np.nan); continue
        med.append(float(np.median(seg))); hov.append(float(np.mean(seg < hover_thresh)))
    return np.array(med, float), np.array(hov, float), sp


def _stat(a):
    a = np.array(a, float); a = a[~np.isnan(a)]
    return {"n": int(len(a)), "median": float(np.median(a)) if len(a) else None,
            "mean": float(np.mean(a)) if len(a) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="dir holding the two arm subdirs (one seed)")
    ap.add_argument("--arm-a", required=True)
    ap.add_argument("--arm-b", required=True)
    ap.add_argument("--density", default="intensity_0_16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--from-outcome", default="timeout", help="arm-a outcome of the converted set")
    ap.add_argument("--to-outcome", default="success", help="arm-b outcome of the converted set")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--hover-thresh", type=float, default=0.1)
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--contact-slack", type=float, default=0.25)
    args = ap.parse_args()
    contact = args.robot_radius + args.obstacle_radius

    la, tra, ala = label_arm(args.eval_dir, args.arm_a, args.density, args.episode_length, contact, args.contact_slack)
    lb, trb, alb = label_arm(args.eval_dir, args.arm_b, args.density, args.episode_length, contact, args.contact_slack)
    goal = load(args.eval_dir, args.arm_a, args.density, "goal_positions")

    from collections import Counter
    conv = np.array([(la[i] == args.from_outcome and lb[i] == args.to_outcome) for i in range(len(la))])
    idx = np.where(conv)[0]

    ha = heading_misalign(tra, ala, goal, args.window)
    hb = heading_misalign(trb, alb, goal, args.window)
    cmda = load(args.eval_dir, args.arm_a, args.density, "commands")
    cmdb = load(args.eval_dir, args.arm_b, args.density, "commands")
    ma, hova, _ = speed_envelope(cmda, ala, args.window, args.hover_thresh)
    mb, hovb, spb = speed_envelope(cmdb, alb, args.window, args.hover_thresh)

    # fall test on arm-b: pre-termination speed peak, fall vs non-fall
    fall_peak, nonfall_peak = [], []
    for i in range(len(lb)):
        a = min(int(alb[i]), cmdb.shape[1])
        if a < 4:
            continue
        peak = float(spb[i, a - 3:a].max())
        (fall_peak if lb[i] == "fall" else nonfall_peak).append(peak)

    res = {
        "arm_a": args.arm_a, "arm_b": args.arm_b, "density": args.density,
        "from_outcome": args.from_outcome, "to_outcome": args.to_outcome,
        "outcome_counts": {"arm_a": dict(Counter(la)), "arm_b": dict(Counter(lb))},
        "n_converted": int(conv.sum()),
        "converted_contrast": {
            "heading_misalign_rad": {"arm_a": _stat(ha[idx]), "arm_b": _stat(hb[idx])},
            "commanded_speed_med": {"arm_a": _stat(ma[idx]), "arm_b": _stat(mb[idx])},
            "hover_fraction": {"arm_a": _stat(hova[idx]), "arm_b": _stat(hovb[idx])},
        },
        "fall_vs_nonfall_speed_peak_armb": {"fall": _stat(fall_peak), "nonfall": _stat(nonfall_peak)},
    }
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
