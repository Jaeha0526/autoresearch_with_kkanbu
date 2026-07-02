#!/usr/bin/env python3
"""offline_gate_firing_reconstruction.py

For a GATED-MODULE intervention (a danger-window gate that decides WHEN an auxiliary head
acts), decide on the residual collisions whether the failure is:
  - GATE-CALIBRATION miss: the gate NEVER fired on the offending obstacle (it never entered
    the forward sensing cone within the trigger range) -> widen the gate trigger; or
  - HEAD-SATURATION: the gate DID fire on the offending obstacle (it was in the cone within
    range) yet the path shows no avoidance -> the head output is the bottleneck (re-scale /
    densify supervision / add capacity), NOT the gate.

It RECONSTRUCTS the gate purely from logged geometry (NO eval re-run, NO retraining): at
each timestep it computes the robot heading (from path motion; valid for unicycle pure-
pursuit where emitted vy==0), the relative bearing to every obstacle, and flags the gate as
"fired on the offending obstacle" if that obstacle was within +-(--cone-deg) of heading at a
SURFACE range < --danger-range at any point on the approach. A flip positive-control reports
the gate-fire rate on collision->success episodes (should be high).

This separates the two causes the aggregate cannot — and it forks the next experiment
(gate-trigger vs head-output). Best used WITH paired_residual_failure_taxonomy.py: feed it
the SAME-obstacle residual set, where a near-zero clearance delta + a fired gate is the
clean head-saturation signature.

INPUT  : --arm-a-eval (gated intervention) + --arm-b-eval (matched baseline, for the
         offending-obstacle reference and the collision->success flip control).
OUTPUT : --output JSON, per density.

Gate params default to the pil_trajectory-B3 nudge head (forward half-cone ~45deg,
danger_threshold 0.30 * max_range 10m = 3.0m surface). Override for other gate geometries.

Applicable when: ANY gated/conditional-module intervention whose residual you must attribute
to gate-coverage vs module-output, and you cannot (or should not) re-run instrumented eval.

Usage:
  python autoresearch_round5a/tools/offline_gate_firing_reconstruction.py \
    --arm-a-eval <gated_eval_dir> --arm-b-eval <baseline_eval_dir> \
    --densities 0.12,0.16 --output gate_recon.json \
    [--cone-deg 45] [--danger-range 3.0] [--obs-radius 0.3] \
    [--contact-dist 0.6] [--goal-radius 0.5] [--room-half 14.9]
"""
import argparse, json, os
import numpy as np


def _load(eval_root, tag):
    p = os.path.join(eval_root, "density", f"intensity_{tag}")
    return (np.load(p + "/trajectories.npy"),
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
    return int(k), float(dd[t, k])


def _fired_on(path, obs_pt, cone_deg, danger_range, obs_radius):
    """Did the gate fire on a single obstacle anywhere along path?"""
    d = np.diff(path, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    th = np.concatenate([th[:1], th])
    rel = obs_pt[None, :] - path
    rng = np.linalg.norm(rel, axis=1) - obs_radius
    brg = np.arctan2(rel[:, 1], rel[:, 0])
    dbear = np.abs((brg - th + np.pi) % (2 * np.pi) - np.pi)
    return bool(((dbear <= np.deg2rad(cone_deg)) & (rng < danger_range)).any())


def analyze(a_root, b_root, tag, args):
    ta, oa, ga = _load(a_root, tag)
    tb, ob, gb = _load(b_root, tag)
    if not (np.allclose(oa, ob) and np.allclose(ga, gb)):
        raise SystemExit(f"[FATAL] layouts not matched at density {tag}")
    N = ta.shape[0]
    fired_silent = 0; never_fired = 0; n_same = 0
    flip_fired = 0; n_flip = 0
    for e in range(N):
        obs = _valid(oa[e], args.room_half)
        pa = _epath(ta[e]); pb = _epath(tb[e])
        ka, da = _offender(pa, obs); kb, db = _offender(pb, obs)
        coll_a = da < args.contact_dist; coll_b = db < args.contact_dist
        succ_a = np.linalg.norm(pa - ga[e], axis=1).min() < args.goal_radius
        if coll_b and not coll_a and succ_a:
            n_flip += 1
            flip_fired += int(_fired_on(pa, obs[kb], args.cone_deg, args.danger_range, args.obs_radius))
        if coll_a and coll_b and ka == kb:
            n_same += 1
            if _fired_on(pa, obs[kb], args.cone_deg, args.danger_range, args.obs_radius):
                fired_silent += 1
            else:
                never_fired += 1
    return dict(density=tag, n_same_obstacle_residual=n_same,
                gate_fired_but_silent_HEAD_SATURATION=fired_silent,
                gate_never_fired_CALIBRATION_miss=never_fired,
                frac_head_saturation=float(fired_silent / max(1, n_same)),
                flip_positive_control=f"{flip_fired}/{n_flip}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True, help="gated intervention eval root")
    ap.add_argument("--arm-b-eval", required=True, help="matched baseline eval root")
    ap.add_argument("--densities", default="0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cone-deg", type=float, default=45.0, help="forward half-cone of the gate (deg)")
    ap.add_argument("--danger-range", type=float, default=3.0, help="gate trip surface range (m)")
    ap.add_argument("--obs-radius", type=float, default=0.3)
    ap.add_argument("--contact-dist", type=float, default=0.6)
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--room-half", type=float, default=14.9)
    args = ap.parse_args()
    tags = [d.strip().replace(".", "_") for d in args.densities.split(",")]
    results = {t: analyze(args.arm_a_eval, args.arm_b_eval, t, args) for t in tags}
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
