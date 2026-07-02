#!/usr/bin/env python
"""goal_heading_alignment_vs_geometry_profile.py

Does a nav policy POINT AT THE GOAL, and where does that break down — near
obstacles (clutter cap) or far from the goal (goal-representation-range cap)?

Goal-heading alignment = cos( realized motion direction, direction-to-goal ),
computed per timestep from trajectories.npy + goal_positions.npy. Frame note:
the robot's body-forward axis ~= its instantaneous travel direction, so this
motion-alignment is a faithful proxy for whether the emitted body-frame command
points at the goal. Reported per arm, binned by (a) nearest-obstacle distance
and (b) distance-to-goal, plus command composition (vx / |vy| / |vyaw| in
conflict vs open), obstacle-contact fraction, and success-vs-failure alignment.

Interpretation: a profile that is FLAT and KNOB-INVARIANT across arms is a
representational cap the swept scalar cannot move; one that DEGRADES with a
geometry axis AND MOVES with the knob is a real lever. A decay dominated by the
distance-to-goal axis (competent only in terminal approach) is a
goal-representation-RANGE cap, not a clutter cap.

Applicable when: localizing a navigation failure in the DIRECTIONAL channel for
any velocity-output stream, and testing whether a single-axis sweep moves it.

Usage:
  python goal_heading_alignment_vs_geometry_profile.py \
      --eval-dirs <armA_root> <armB_root> ... [--labels a b ...] \
      [--densities 0.16 0.12] [--output out.json]
"""
import argparse, json, numpy as np
import _nav_eval_common as C

OBIN = [0, 0.8, 1.2, 2.0, 4.0, 1e9]; OLAB = ["<0.8", "0.8-1.2", "1.2-2", "2-4", ">4"]
GBIN = [0, 3, 7, 12, 18, 1e9]; GLAB = ["<3", "3-7", "7-12", "12-18", ">18"]


def _m(x):
    return float(np.mean(x)) if len(x) else None


def analyze_arm(roots, densities):
    out = {}
    for dens in densities:
        ao = {i: [] for i in range(5)}; ag = {i: [] for i in range(5)}
        vxc=[];vxo=[];vyc=[];vyo=[];ywc=[];ywo=[];contact=[];al_s=[];al_f=[]
        for root in roots:
            for arm in C.find_arm_dirs(root):
                d = C.load_intensity(arm, dens)
                if d is None:
                    continue
                T = d["T"]
                reached = C.reached_mask(d["traj"], d["goal"], d["s2g"], T)
                for e in range(d["cmd"].shape[0]):
                    tr = d["traj"][e]
                    disp = np.diff(tr, axis=0); dl = np.linalg.norm(disp, axis=1)
                    gdir = d["goal"][e] - tr[:T]; gl = np.linalg.norm(gdir, axis=1)
                    nod = C.nearest_obs_dist(tr[:T], d["obs"][e])
                    aw = int(d["s2g"][e]) if reached[e] else T
                    mv = (dl[:T] > 1e-3) & (np.arange(T) < aw) & (gl > 1e-6)
                    if mv.sum() == 0:
                        continue
                    cosv = (disp[:T][mv] * gdir[mv]).sum(1) / (dl[:T][mv] * gl[mv])
                    bi = np.digitize(nod[mv], OBIN) - 1; gi = np.digitize(gl[mv], GBIN) - 1
                    for i in range(5):
                        if (bi == i).any(): ao[i].append(cosv[bi == i].mean())
                        if (gi == i).any(): ag[i].append(cosv[gi == i].mean())
                    (al_s if reached[e] else al_f).append(cosv.mean())
                    sw = np.arange(T) < aw
                    cm = (nod < 1.2) & sw; om = (nod > 2.0) & sw
                    if cm.any():
                        vxc.append(d["cmd"][e, cm, 0].mean()); vyc.append(np.abs(d["cmd"][e, cm, 1]).mean()); ywc.append(np.abs(d["cmd"][e, cm, 2]).mean())
                    if om.any():
                        vxo.append(d["cmd"][e, om, 0].mean()); vyo.append(np.abs(d["cmd"][e, om, 1]).mean()); ywo.append(np.abs(d["cmd"][e, om, 2]).mean())
                    contact.append((nod[:aw] < C.GOAL_R).mean())
        out[dens] = dict(
            align_vs_obstacle={OLAB[i]: _m(ao[i]) for i in range(5)},
            align_vs_goaldist={GLAB[i]: _m(ag[i]) for i in range(5)},
            vx_conflict=_m(vxc), vx_open=_m(vxo), absvy_conflict=_m(vyc), absvy_open=_m(vyo),
            absvyaw_conflict=_m(ywc), absvyaw_open=_m(ywo),
            contact_frac=_m(contact), align_success=_m(al_s), align_failure=_m(al_f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--densities", nargs="*", default=C.DEFAULT_DENSITIES)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    labels = a.labels or [f"arm{i}" for i in range(len(a.eval_dirs))]
    res = {lab: analyze_arm([root], a.densities) for lab, root in zip(labels, a.eval_dirs)}
    for dens in a.densities:
        print(f"\n=== density {dens}: goal-heading alignment vs DISTANCE-TO-GOAL ===")
        print(f"{'label':>12} | " + "  ".join(f"{l:>6}" for l in GLAB) + " | al_succ al_fail")
        for lab in labels:
            r = res[lab].get(dens)
            if not r: continue
            g = r["align_vs_goaldist"]
            print(f"{lab:>12} | " + "  ".join(f"{(g[l] if g[l] is not None else float('nan')):6.3f}" for l in GLAB)
                  + f" | {r['align_success']:.3f}  {r['align_failure']:.3f}")
    if a.output:
        json.dump(res, open(a.output, "w"), indent=2); print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
