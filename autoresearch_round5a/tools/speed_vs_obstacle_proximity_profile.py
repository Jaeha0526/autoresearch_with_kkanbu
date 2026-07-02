#!/usr/bin/env python
"""speed_vs_obstacle_proximity_profile.py

Does a velocity-output nav policy MODULATE its emitted speed near clutter, or
drive at a constant speed regardless (and, when it fails, does it FREEZE at
geometry or WANDER in open space)?

For each arm (a swept-hyperparameter value or seed pool), from per-episode
commands.npy + trajectories.npy + obstacle_positions.npy this reports, at each
density:
  - emitted planar speed |(vx,vy)| binned by nearest-obstacle distance
    (a flat profile => no geometry-conditioned slowdown to sharpen)
  - conflict-zone freeze fraction (speed < --freeze-speed within --conflict m)
  - non-success split into FREEZE (mean active speed < --freeze-mean) vs WANDER,
    with mean final distance-to-goal (freeze-at-geometry vs wander-in-open)

Applicable when: attributing a velocity policy's high-density collapse to a speed
channel — testing whether a swept knob (reward-scale, AWR-temperature, ...) can
move speed-vs-clutter behavior, or whether speed is a dead, knob-invariant channel.
Compare arms to see if the profile is flat & knob-invariant.

Usage:
  python speed_vs_obstacle_proximity_profile.py \
      --eval-dirs <armA_root> <armB_root> ... [--labels a b ...] \
      [--densities 0.16 0.12] [--conflict 1.2] [--freeze-speed 0.10] \
      [--freeze-mean 0.25] [--output out.json]
Each --eval-dirs entry may be a single arm dir OR a tree (seed_*/beta_*); all
density/ dirs under it are pooled into that label.
"""
import argparse, json, numpy as np
import _nav_eval_common as C

OBIN = [0, 0.8, 1.2, 2.0, 4.0, 1e9]; OLAB = ["<0.8", "0.8-1.2", "1.2-2", "2-4", ">4"]


def analyze_arm(roots, densities, conflict, fspeed, fmean):
    out = {}
    for dens in densities:
        c_spd = []; c_frz = []; o_spd = []
        spd_bin = {i: [] for i in range(5)}
        n_ns = n_frz = n_wan = 0; frz_dwell = []; to_final = []
        for root in roots:
            for arm in C.find_arm_dirs(root):
                d = C.load_intensity(arm, dens)
                if d is None:
                    continue
                reached = C.reached_mask(d["traj"], d["goal"], d["s2g"], d["T"])
                for e in range(d["cmd"].shape[0]):
                    spd = np.linalg.norm(d["cmd"][e, :, :2], axis=1)
                    nod = C.nearest_obs_dist(d["traj"][e, : d["T"]], d["obs"][e])
                    d2g = np.linalg.norm(d["traj"][e] - d["goal"][e], axis=1)
                    aw = int(d["s2g"][e]) if reached[e] else d["T"]
                    aw = max(aw, 1)
                    sp = spd[:aw]; nd = nod[:aw]
                    conf = nd < conflict; opn = nd > 2.0
                    if conf.any():
                        c_spd.append(sp[conf].mean()); c_frz.append((sp[conf] < fspeed).mean())
                    if opn.any():
                        o_spd.append(sp[opn].mean())
                    bi = np.digitize(nd, OBIN) - 1
                    for b in range(5):
                        if (bi == b).any():
                            spd_bin[b].append(sp[bi == b].mean())
                    if not reached[e]:
                        n_ns += 1; to_final.append(d2g[aw - 1])
                        if sp.mean() < fmean:
                            n_frz += 1
                            low = sp < fspeed
                            if low.any():
                                frz_dwell.append((nd[low] < conflict).mean())
                        else:
                            n_wan += 1
        out[dens] = dict(
            conf_speed=_m(c_spd), conf_freeze_frac=_m(c_frz), open_speed=_m(o_spd),
            speed_by_obsdist={OLAB[b]: _m(spd_bin[b]) for b in range(5)},
            n_nonsuccess=n_ns, n_freeze=n_frz, n_wander=n_wan,
            freeze_dwell_near_obstacle_frac=_m(frz_dwell),
            timeout_final_dist_to_goal=_m(to_final))
    return out


def _m(x):
    return float(np.mean(x)) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--densities", nargs="*", default=C.DEFAULT_DENSITIES)
    ap.add_argument("--conflict", type=float, default=1.2)
    ap.add_argument("--freeze-speed", type=float, default=0.10)
    ap.add_argument("--freeze-mean", type=float, default=0.25)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    labels = a.labels or [f"arm{i}" for i in range(len(a.eval_dirs))]
    res = {}
    for lab, root in zip(labels, a.eval_dirs):
        res[lab] = analyze_arm([root], a.densities, a.conflict, a.freeze_speed, a.freeze_mean)
    for dens in a.densities:
        print(f"\n=== density {dens} ===")
        print(f"{'label':>12} | conf_spd freeze% | open_spd | speed by obsdist "
              f"{'/'.join(OLAB)} | nonsucc(frz/wan) frzNearObs% TOfinal")
        for lab in labels:
            r = res[lab].get(dens)
            if not r:
                continue
            sb = "/".join("--" if r["speed_by_obsdist"][l] is None else f"{r['speed_by_obsdist'][l]:.2f}" for l in OLAB)
            print(f"{lab:>12} | {r['conf_speed']:.3f} {100*(r['conf_freeze_frac'] or 0):4.1f}% | "
                  f"{r['open_speed']:.3f} | {sb} | {r['n_nonsuccess']}({r['n_freeze']}/{r['n_wander']}) "
                  f"{100*(r['freeze_dwell_near_obstacle_frac'] or 0):4.1f}% {r['timeout_final_dist_to_goal']:.1f}")
    if a.output:
        json.dump(res, open(a.output, "w"), indent=2)
        print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
