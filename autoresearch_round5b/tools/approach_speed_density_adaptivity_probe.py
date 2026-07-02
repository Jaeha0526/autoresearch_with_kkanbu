"""Frame-robust approach-speed / density-adaptivity probe for V5 navigation evals.

Purpose
-------
Companion to `collision_approach_command_probe.py`, but uses ACTUAL planar speed derived
from trajectory finite-differences (ctrl_dt) instead of body-frame commands. This avoids a
sign-convention hazard: some streams (e.g. pure_rl-B3) emit predominantly NEGATIVE body-frame
vx, which inverts the command tool's forward-positive `brake_ratio` and makes it unreliable.
Trajectory-derived speed is frame-unambiguous.

For each episode it classifies success vs collision by nearest-obstacle clearance at the
termination step, then reports split by cohort x density x arm:
  - cruise      : mean planar speed over the whole episode (m/s)
  - entry       : mean planar speed in the window BEFORE the final-approach window
                  (speed going INTO the conflict, before any last-moment brake)
  - approach    : mean planar speed in the final `--window` steps before termination
  - decel       : entry - approach (>0 => the policy slows on approach; ~0 => cruises in)
  - onset_speed : planar speed at the brake-onset step (first body-frame vx<thresh in window)
Plus a density-adaptivity line: the SUCCESS-cohort entry speed across density (the "commit
law"). A DENSITY-BLIND commit law keeps entry/cruise speed FLAT across density; a
density-ADAPTIVE one lowers entry speed as density rises.

The fingerprint of a caution/braking reward that FAILED to induce anticipation: near-cruise
approach speed at all densities, ~0 decel even in the collision cohort, and a flat
success-cohort entry-speed-vs-density curve — i.e. the collisions are deceleration/geometry
bound, not reaction-horizon bound.

Input
-----
--eval-dir : one or more arm roots (comma-separated or repeat the flag). Each may be a
             `.../seed_S/density` dir OR a parent containing `seed_*/density`. Globs
             `intensity_<d>/{trajectories,commands,obstacle_positions}.npy`.
--arm-name : optional comma-separated names aligned with --eval-dir (default: dir basenames).
--densities: comma list (default 0.04,0.08,0.12,0.16).
--ctrl-dt  : control timestep for speed (default 0.02 s).
--window / --pre : final-approach and entry window lengths in steps (default 25 / 25).
--coll-radius : clearance (m) below which an early-terminated episode is a collision (0.9).
--brake-thresh: body-frame vx threshold defining brake onset (default -0.05).
--sentinel : |coord| above which an obstacle slot is padding (default 500).
--output   : optional JSON path.

Output
------
Printed per-arm table + density-adaptivity summary + optional JSON. CPU-only, seconds.

Applicable when
---------------
Diagnosing WHY a caution/braking/anticipation reward or observation change helps at moderate
density but not the densest cell — separating "the policy brakes/slows too late" from "the
policy never slows (density-blind commit law) so the ceiling is deceleration/geometry, not
timing". Robust to streams whose body-frame command sign convention breaks the
command-based brake_ratio. Schema: `main.py evaluate` per-`intensity_*` npy arrays.
"""
import argparse, glob, json, os
import numpy as np


def term_step(tr):
    mv = np.abs(np.diff(tr, axis=0)).sum(1)
    moving = np.where(mv > 1e-4)[0]
    return int(moving[-1] + 1) if len(moving) else 0


def planar_speed(tr, ctrl_dt):
    return np.linalg.norm(np.diff(tr, axis=0), axis=1) / ctrl_dt


def find_intensity_dirs(eval_dir, t):
    d = sorted(glob.glob(os.path.join(eval_dir, f"intensity_{t}")))
    d += sorted(glob.glob(os.path.join(eval_dir, "seed_*", "density", f"intensity_{t}")))
    return sorted(set(d))


def analyze(eval_dir, densities, a):
    out = {}
    for tag in densities:
        t = tag.replace(".", "_")
        rows = {"success": [], "collision": []}
        for d in find_intensity_dirs(eval_dir, t):
            tr = np.load(os.path.join(d, "trajectories.npy"))
            obs = np.load(os.path.join(d, "obstacle_positions.npy"))
            cmd = np.load(os.path.join(d, "commands.npy"))
            for i in range(tr.shape[0]):
                ts = term_step(tr[i])
                if ts < 2:
                    continue
                ob = obs[i][np.abs(obs[i]).max(-1) < a.sentinel]
                if len(ob) == 0:
                    continue
                clr = np.linalg.norm(ob - tr[i, ts], axis=1).min()
                cls = "collision" if clr < a.coll_radius else "success"
                sp = planar_speed(tr[i, :ts + 1], a.ctrl_dt)
                if len(sp) < a.window + a.pre + 5:
                    continue
                approach = sp[-a.window:].mean()
                entry = sp[-(a.window + a.pre):-a.window].mean()
                cruise = sp.mean()
                lo = max(1, ts - a.window)
                vx = cmd[i, lo:ts, 0]
                onset_sp = np.nan
                br = vx < a.brake_thresh
                if br.any():
                    onset = lo + int(np.argmax(br))
                    if onset < len(sp):
                        onset_sp = sp[onset]
                rows[cls].append((cruise, entry, approach, entry - approach, onset_sp))
        out[tag] = {c: np.array(v) for c, v in rows.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="comma-separated arm roots (or repeat)")
    ap.add_argument("--arm-name", default=None)
    ap.add_argument("--densities", default="0.04,0.08,0.12,0.16")
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--pre", type=int, default=25)
    ap.add_argument("--coll-radius", type=float, default=0.9)
    ap.add_argument("--brake-thresh", type=float, default=-0.05)
    ap.add_argument("--sentinel", type=float, default=500.0)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()

    arms = [x for x in a.eval_dir.split(",") if x]
    names = a.arm_name.split(",") if a.arm_name else [os.path.basename(x.rstrip("/")) for x in arms]
    densities = a.densities.split(",")
    blob = {}
    for name, root in zip(names, arms):
        res = analyze(root, densities, a)
        print(f"\n################## {name} ##################")
        print(f"{'dens':>5} {'class':>10} {'n':>4} {'cruise':>7} {'entry':>7} {'approach':>9} {'decel':>7} {'onset_sp':>8}")
        adapt = []
        for tag in densities:
            for c in ("success", "collision"):
                arr = res[tag][c]
                if len(arr) == 0:
                    continue
                print(f"{tag:>5} {c:>10} {len(arr):>4} {arr[:,0].mean():>7.3f} {arr[:,1].mean():>7.3f} "
                      f"{arr[:,2].mean():>9.3f} {arr[:,3].mean():>7.3f} {np.nanmean(arr[:,4]):>8.3f}")
            s = res[tag]["success"]
            adapt.append(float(s[:, 1].mean()) if len(s) else float("nan"))
        print(f"  success-entry-speed by density {densities} = " + ", ".join(f"{x:.3f}" for x in adapt)
              + f"  (drop {densities[0]}->{densities[-1]} = {adapt[0]-adapt[-1]:+.3f}; large drop => density-adaptive)")
        blob[name] = {tag: {c: res[tag][c].tolist() for c in res[tag]} for tag in densities}
    if a.output:
        json.dump(blob, open(a.output, "w"), indent=2)
        print("wrote", a.output)


if __name__ == "__main__":
    main()
