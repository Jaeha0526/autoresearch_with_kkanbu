#!/usr/bin/env python3
"""paired_flip_correction_geometry.py

Mechanism probe for a filter/aux-head/gated-module intervention layered on a frozen
nav policy, evaluated against a MATCHED-LAYOUT baseline. Answers: "WHEN the intervention
converts a collision into a success, HOW does it do it — by steering EARLIER & GENTLER,
by a LATE PANIC SWERVE, or by GLOBAL BRAKING?"

On matched layouts (obstacle_positions + goal_positions must be byte-identical between
the two arms — verified at load), it:
  - geometrically reclassifies each episode (collision = robot center within --contact-dist
    of any obstacle; success = path-min-dist-to-goal < --goal-radius), robust to
    non-terminal-collision envs,
  - finds collision->success FLIP episodes (baseline collides, arm-A is clean & succeeds),
  - for each flip measures: clearance GAIN at the baseline-offending obstacle
    (armA_min_dist - baseline_min_dist), the path-divergence ONSET distance-to-obstacle
    (how early the correction starts), and approach-window |vyaw| & vx deltas.

A positive clearance gain that ONSETS far from the obstacle with LOWER |vyaw| =
earlier-gentler-steer. High |vyaw| near contact = late-panic-swerve. Large negative vx =
global brake. NOTE: in pure-pursuit unicycle paradigms emitted vy==0; lateral correction
shows up as vyaw + path geometry, which is why clearance is measured geometrically.

INPUT  : --arm-a-eval / --arm-b-eval each = an eval root containing
         density/intensity_<tag>/{trajectories,commands,obstacle_positions,goal_positions}.npy
OUTPUT : --output JSON with per-density flip stats.

Applicable when: any matched-layout paired nav A/B where you must explain the POSITIVE
mechanism of an intervention (not just that it helped). Complements
collision_geolocation_paired_contrast.py (which localizes WHERE collisions move) by
characterizing the KINEMATIC SIGNATURE of the wins.

Usage:
  python autoresearch_round5a/tools/paired_flip_correction_geometry.py \
    --arm-a-eval <intervention_eval_dir> --arm-b-eval <baseline_eval_dir> \
    --densities 0.12,0.16 --output flip_geom.json \
    [--contact-dist 0.6] [--goal-radius 0.5] [--obs-radius 0.3] [--room-half 14.9] \
    [--divergence-thresh 0.15] [--approach-window 80]
"""
import argparse, json, os
import numpy as np


def _load(eval_root, tag):
    p = os.path.join(eval_root, "density", f"intensity_{tag}")
    return (np.load(p + "/trajectories.npy"), np.load(p + "/commands.npy"),
            np.load(p + "/obstacle_positions.npy"), np.load(p + "/goal_positions.npy"))


def _valid(o, room_half):
    m = (np.abs(o[:, 0]) < room_half) & (np.abs(o[:, 1]) < room_half)
    return o[m]


def _epath(t):
    d = np.linalg.norm(np.diff(t, axis=0), axis=1)
    mv = np.where(d > 1e-4)[0]
    return t[:(mv[-1] + 2) if len(mv) else 1]


def _offender(path, obs):
    dd = np.linalg.norm(path[:, None, :] - obs[None, :, :], axis=2)
    t, k = np.unravel_index(dd.argmin(), dd.shape)
    return int(k), int(t), float(dd[t, k])


def analyze(a_root, b_root, tag, args):
    ta, ca, oa, ga = _load(a_root, tag)
    tb, cb, ob, gb = _load(b_root, tag)
    if not (np.allclose(oa, ob) and np.allclose(ga, gb)):
        raise SystemExit(f"[FATAL] layouts not matched at density {tag}; this tool needs paired layouts")
    N = ta.shape[0]
    gains, onsets, yaw_b, yaw_a, vx_b, vx_a = [], [], [], [], [], []
    n_flip = 0
    for e in range(N):
        obs = _valid(oa[e], args.room_half)
        pa = _epath(ta[e]); pb = _epath(tb[e])
        ka, _, da = _offender(pa, obs); kb, tbc, db = _offender(pb, obs)
        coll_a = da < args.contact_dist; coll_b = db < args.contact_dist
        succ_a = np.linalg.norm(pa - ga[e], axis=1).min() < args.goal_radius
        if coll_b and not coll_a and succ_a:
            n_flip += 1
            oc = obs[kb]
            gains.append(float(np.linalg.norm(pa - oc, axis=1).min() - np.linalg.norm(pb - oc, axis=1).min()))
            L = min(len(pa), len(pb))
            div = np.linalg.norm(pa[:L] - pb[:L], axis=1)
            di = np.where(div > args.divergence_thresh)[0]
            if len(di):
                onsets.append(float(np.linalg.norm(pb[di[0]] - oc)))
            w0 = max(0, tbc - args.approach_window); w1 = min(tbc + 1, ca.shape[1])
            yaw_a.append(float(np.abs(ca[e, w0:w1, 2]).mean())); yaw_b.append(float(np.abs(cb[e, w0:w1, 2]).mean()))
            vx_a.append(float(ca[e, w0:w1, 0].mean())); vx_b.append(float(cb[e, w0:w1, 0].mean()))
    out = dict(density=tag, n_flip=n_flip)
    if gains:
        g = np.array(gains)
        out.update(clearance_gain_mean=float(g.mean()), clearance_gain_median=float(np.median(g)),
                   clearance_gain_frac_pos=float((g > 0).mean()))
    if onsets:
        o = np.array(onsets)
        out.update(onset_dist_mean=float(o.mean()), onset_dist_median=float(np.median(o)))
    if yaw_b:
        out.update(approach_absyaw_base=float(np.mean(yaw_b)), approach_absyaw_armA=float(np.mean(yaw_a)),
                   approach_absyaw_delta=float(np.mean(yaw_a) - np.mean(yaw_b)),
                   approach_vx_base=float(np.mean(vx_b)), approach_vx_armA=float(np.mean(vx_a)),
                   approach_vx_delta=float(np.mean(vx_a) - np.mean(vx_b)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True, help="intervention eval root")
    ap.add_argument("--arm-b-eval", required=True, help="matched baseline eval root")
    ap.add_argument("--densities", default="0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--contact-dist", type=float, default=0.6)
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--obs-radius", type=float, default=0.3)
    ap.add_argument("--room-half", type=float, default=14.9)
    ap.add_argument("--divergence-thresh", type=float, default=0.15)
    ap.add_argument("--approach-window", type=int, default=80)
    args = ap.parse_args()
    tags = [d.strip().replace(".", "_") for d in args.densities.split(",")]
    results = {t: analyze(args.arm_a_eval, args.arm_b_eval, t, args) for t in tags}
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
