"""Lateral-escape geometry + goal-pursuit-bias probe for V5 navigation collision cohorts.

Purpose
-------
Implements the R3 cross-stream "ceiling" diagnostic for the high-density COLLISION cohort:
decides whether a policy's densest-cell collisions are (A) a genuine LATERAL-ESCAPE GEOMETRY
ceiling (corridors physically narrower than the robot) and/or (B) a DENSITY-BLIND,
GOAL-BIASED COMMIT LAW (the policy steers toward the goal THROUGH the field rather than to
the available open gap). Both are levers a reward term on a braking primitive cannot touch;
they are cracked only by gap-aware perception (global attention over LIDAR) or a genuinely
density-adaptive commit law (privileged critic).

For each collision episode (nearest-obstacle clearance at termination < --coll-radius) at the
requested density it reports, per arm:
  (A) free corridor width = median nn obstacle spacing (within --spacing-radius) - 2*obs_radius;
      compared to robot diameter (2*robot_radius); fraction of collisions in sub-robot-width
      corridors (a genuine box-in no primitive fixes).
  (B) at --preconflict steps before termination: robot MOTION bearing (position delta) vs the
      GOAL bearing and vs the max-angular-ESCAPE-gap bearing among obstacles within
      --gap-radius. Small motion-vs-goal + large motion-vs-escape => the policy drives at the
      goal and ignores the open gap (the density-blind goal-pursuit-bias signature).

Comparing two arms (candidate vs control) on (B) isolates whether an intervention changed the
STEERING-under-conflict law at all (if the two arms match, the intervention did not).

Input
-----
--eval-dir : one or more arm roots (comma-separated or repeat). Each may be a
             `.../seed_S/density` dir OR a parent containing `seed_*/density`.
--arm-name : optional comma-separated names aligned with --eval-dir.
--density  : single density tag to analyze (default 0.16, the densest cell).
--coll-radius : collision clearance threshold (default 0.9).
--obs-radius / --robot-radius : geometry (default 0.3 / 0.3; robot diameter 0.6 m).
--gap-radius / --spacing-radius : neighbourhoods for escape gap / spacing (default 3.0 / 2.0).
--preconflict : steps before termination to read the conflict-state bearings (default 10).
--sentinel : |coord| above which an obstacle slot is padding (default 500).
--output   : optional JSON path.

Output
------
Printed per-arm summary + optional JSON. CPU-only, seconds. Needs `goal_positions.npy` in each
`intensity_*` dir for the goal-bearing read (present in the standard V5 eval schema).

Applicable when
---------------
Diagnosing WHY a caution/braking reward or an observation change fails to crack the densest
cell — establishing whether the ceiling is genuine geometry (sub-robot-width corridors) and/or
a density-blind goal-pursuit commit law, i.e. whether the remaining lever is perception/critic
rather than reward. Any V5 stream whose eval writes per-`intensity_*` npy
(trajectories, obstacle_positions, goal_positions).
"""
import argparse, glob, json, os
import numpy as np


def term_step(tr):
    mv = np.abs(np.diff(tr, axis=0)).sum(1)
    moving = np.where(mv > 1e-4)[0]
    return int(moving[-1] + 1) if len(moving) else 0


def find_intensity_dirs(eval_dir, t):
    d = sorted(glob.glob(os.path.join(eval_dir, f"intensity_{t}")))
    d += sorted(glob.glob(os.path.join(eval_dir, "seed_*", "density", f"intensity_{t}")))
    return sorted(set(d))


def max_gap_bearing(rel):
    if len(rel) == 0:
        return 360.0, 0.0
    ang = np.sort(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360.0)
    if len(ang) == 1:
        return 360.0, np.radians((ang[0] + 180.0) % 360.0)
    ext = np.concatenate([ang, [ang[0] + 360.0]])
    gaps = np.diff(ext)
    k = int(gaps.argmax())
    return float(gaps.max()), np.radians(((ext[k] + ext[k + 1]) / 2.0) % 360.0)


def nn_spacing(obs, center, within):
    d = np.linalg.norm(obs - center, axis=1)
    loc = obs[d < within]
    if len(loc) < 2:
        return np.nan
    D = np.linalg.norm(loc[:, None, :] - loc[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))


def ang_diff_deg(a, b):
    return np.degrees(np.abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def analyze(eval_dir, tag, a):
    t = tag.replace(".", "_")
    robot_d = 2 * a.robot_radius
    free_gaps, boxed = [], []
    m2goal, m2esc, gaps = [], [], []
    ncoll = 0
    for d in find_intensity_dirs(eval_dir, t):
        tr = np.load(os.path.join(d, "trajectories.npy"))
        obs = np.load(os.path.join(d, "obstacle_positions.npy"))
        goals = np.load(os.path.join(d, "goal_positions.npy"))
        for i in range(tr.shape[0]):
            ts = term_step(tr[i])
            if ts < a.preconflict + 2:
                continue
            ob = obs[i][np.abs(obs[i]).max(-1) < a.sentinel]
            if len(ob) == 0 or np.linalg.norm(ob - tr[i, ts], axis=1).min() >= a.coll_radius:
                continue
            ncoll += 1
            sp = nn_spacing(ob, tr[i, ts], a.spacing_radius)
            if not np.isnan(sp):
                fg = sp - 2 * a.obs_radius
                free_gaps.append(fg)
                boxed.append(fg < robot_d)
            cs = ts - a.preconflict
            pos = tr[i, cs]
            vel = tr[i, cs + 1] - tr[i, cs]
            if np.linalg.norm(vel) < 1e-5:
                continue
            mb = np.arctan2(vel[1], vel[0])
            gb = np.arctan2(goals[i, 1] - pos[1], goals[i, 0] - pos[0])
            rel = ob[np.linalg.norm(ob - pos, axis=1) < a.gap_radius] - pos
            gdeg, eb = max_gap_bearing(rel)
            gaps.append(gdeg)
            m2goal.append(ang_diff_deg(mb, gb))
            m2esc.append(ang_diff_deg(mb, eb))
    f = lambda x: float(np.nanmean(x)) if len(x) else float("nan")
    return dict(ncoll=ncoll, robot_d=robot_d, free_gap=f(free_gaps),
                frac_boxed=(float(np.mean(boxed)) if boxed else float("nan")),
                gap_deg=f(gaps), m2goal=f(m2goal), m2esc=f(m2esc), n_bear=len(m2goal))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--arm-name", default=None)
    ap.add_argument("--density", default="0.16")
    ap.add_argument("--coll-radius", type=float, default=0.9)
    ap.add_argument("--obs-radius", type=float, default=0.3)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--gap-radius", type=float, default=3.0)
    ap.add_argument("--spacing-radius", type=float, default=2.0)
    ap.add_argument("--preconflict", type=int, default=10)
    ap.add_argument("--sentinel", type=float, default=500.0)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()

    arms = [x for x in a.eval_dir.split(",") if x]
    names = a.arm_name.split(",") if a.arm_name else [os.path.basename(x.rstrip("/")) for x in arms]
    blob = {}
    for name, root in zip(names, arms):
        r = analyze(root, a.density, a)
        blob[name] = r
        print(f"\n===== {name} :: delta{a.density} COLLISION cohort (n={r['ncoll']}) =====")
        print(f"  free corridor width: {r['free_gap']:.3f} m   (robot diameter {r['robot_d']:.2f} m)")
        print(f"  frac collisions in corridor < robot diameter (genuine box-in): {r['frac_boxed']*100:.1f}%")
        print(f"  local escape-gap at conflict: {r['gap_deg']:.1f} deg")
        print(f"  motion-bearing vs GOAL bearing: {r['m2goal']:.1f} deg   (small => driving at goal)")
        print(f"  motion-bearing vs ESCAPE-gap bearing: {r['m2esc']:.1f} deg   (small => steering to open gap)")
        print(f"  (bearing sample n={r['n_bear']})")
    if a.output:
        json.dump(blob, open(a.output, "w"), indent=2)
        print("wrote", a.output)


if __name__ == "__main__":
    main()
