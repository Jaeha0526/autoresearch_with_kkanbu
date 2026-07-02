"""OOD-tail failure-mode decomposition for a navigation density-sweep eval.

Paradigm-agnostic. For each density in an eval directory, splits the 100 episodes
into success / timeout / collision-or-fall and characterizes the NON-success modes
so you can tell *why* an OOD tail crumbles, not just *that* it does:

  - success/timeout/collision split  (via steps_to_goal + last-moving-step)
  - path-stretch  = actual path length / straight-line(start->goal) distance.
        On the TIMEOUT subset: < 1  => robot covered less net ground than a
        beeline => LOCALLY TRAPPED / halting in clutter (not globally circuitous);
        >> 1 => circuitous detour. (Successes are reported for reference, typ. >1.)
  - heading-residual (rad) = |world-frame motion direction - bearing-to-goal|,
        averaged over the moving steps. Large (~pi/2) => steady MIS-HEADING
        (moving perpendicular to the goal).
  - heading-jitter = std of per-step change in motion direction => OSCILLATION /
        indecision (distinguishes dithering from steady mis-heading).
  - aggregate path_efficiency + command_smoothness pulled from metrics.json.

This decomposition is what distinguishes "policy goes passive", "policy gets
locally trapped", "policy is steadily mis-headed", and "policy dithers" — the four
hypotheses you reach for whenever a high-density / OOD tail collapses.

Input layout (auto-detected): --eval-dir points at a directory containing per-density
subdirs named `intensity_<D>` (R3/R4/main.py-evaluate layout), `density_<D>`
(pil eval), or `d_<D>` (offline_rl eval). Each density subdir must contain
trajectories.npy (N,T+1,2), steps_to_goal.npy (N,), goal_positions.npy (N,2),
commands.npy (N,T,3) and metrics.json.

Usage:
  python autoresearch_round5a/tools/ood_tail_failure_modes.py \
      --eval-dir <eval_dir_or_density_parent> --output <out.json> \
      [--densities 0.12 0.16] [--moving-eps 1e-4] [--timeout-frac 0.9]

Output: JSON keyed by density string, each with the split counts and the
path-stretch / heading-residual / jitter stats for the timeout subset (and
success path-stretch for reference), plus aggregate path_efficiency / smoothness.

Applicable when: characterizing the failure MIX behind a density's success rate —
especially an OOD-tail collapse — for ANY paradigm (RL, IQL, PIL). Complements
compute_composite_score.py (which gives the scalar) by explaining the behavior
behind it, and two_arm_eval_provenance.py (which gives the checkpoint provenance).
"""
import argparse
import glob
import json
import os
import numpy as np

# candidate per-density subdir prefixes across the three eval-pipeline layouts
_PREFIXES = ("intensity_", "density_", "d_")


def _find_density_dirs(eval_dir):
    """Return {density_str: abspath} for every per-density subdir found.

    Handles the main.py-evaluate `density/intensity_0_16` nesting as well as a
    flat parent of `intensity_*` / `density_*` / `d_*` dirs.
    """
    roots = [eval_dir, os.path.join(eval_dir, "density")]
    found = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            full = os.path.join(root, name)
            if not os.path.isdir(full):
                continue
            for pfx in _PREFIXES:
                if name.startswith(pfx):
                    tag = name[len(pfx):]
                    # normalize 0_16 -> 0.16 ; 0.16 stays
                    dstr = tag.replace("_", ".")
                    found.setdefault(dstr, full)
    return found


def _load(d, name):
    p = os.path.join(d, name)
    return np.load(p) if os.path.exists(p) else None


def _metrics(d):
    p = os.path.join(d, "metrics.json")
    if not os.path.exists(p):
        return {}
    m = json.load(open(p))
    return m.get("metrics", m)


def decompose_density(dens_dir, moving_eps=1e-4, timeout_frac=0.9):
    traj = _load(dens_dir, "trajectories.npy")     # (N,T+1,2)
    stg = _load(dens_dir, "steps_to_goal.npy")     # (N,)
    goals = _load(dens_dir, "goal_positions.npy")  # (N,2)
    if traj is None or stg is None or goals is None:
        return {"error": "missing trajectories/steps_to_goal/goal_positions npy"}
    N, Tp1, _ = traj.shape
    horizon = Tp1 - 1
    reached_thresh = horizon - 1   # steps_to_goal < horizon-1 => reached goal

    res = {"success": 0, "timeout": 0, "collision_or_fall": 0}
    st_timeout, st_success = [], []
    head_res, jitter = [], []
    for i in range(N):
        t = traj[i]
        diffs = np.linalg.norm(np.diff(t, axis=0), axis=1)
        moving = np.where(diffs > moving_eps)[0]
        last = int(moving[-1]) if len(moving) else 0
        start, goal = t[0], goals[i]
        sl = float(np.linalg.norm(goal - start)) + 1e-6
        path_len = float(diffs[: last + 1].sum())
        stretch = path_len / sl
        if stg[i] < reached_thresh:
            res["success"] += 1
            st_success.append(stretch)
        elif last >= timeout_frac * horizon:
            res["timeout"] += 1
            st_timeout.append(stretch)
            dx = np.diff(t[: last + 1, 0])
            dy = np.diff(t[: last + 1, 1])
            step_dir = np.arctan2(dy, dx)
            bear = np.arctan2(goal[1] - t[:last, 1], goal[0] - t[:last, 0])
            n = min(len(step_dir), len(bear))
            resid = np.angle(np.exp(1j * (step_dir[:n] - bear[:n])))
            head_res.append(float(np.mean(np.abs(resid))))
            if len(step_dir) > 1:
                dturn = np.angle(np.exp(1j * np.diff(step_dir)))
                jitter.append(float(np.std(dturn)))
        else:
            res["collision_or_fall"] += 1

    m = _metrics(dens_dir)

    def _stat(a):
        a = np.asarray(a, float)
        return None if a.size == 0 else dict(mean=float(a.mean()),
                                             median=float(np.median(a)),
                                             n=int(a.size))
    return {
        "n_episodes": int(N),
        "outcomes": res,
        "timeout_path_stretch": _stat(st_timeout),
        "success_path_stretch": _stat(st_success),
        "timeout_heading_residual_rad": _stat(head_res),
        "timeout_heading_jitter": _stat(jitter),
        "agg_path_efficiency": m.get("path_efficiency"),
        "agg_command_smoothness": m.get("command_smoothness"),
        "agg_rates": {k: m.get(k) for k in ("success_rate", "collision_rate",
                                            "timeout_rate", "fall_rate") if k in m},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="eval dir containing per-density subdirs "
                         "(intensity_*/density_*/d_*), or its `density/` parent")
    ap.add_argument("--output", required=True, help="output JSON path")
    ap.add_argument("--densities", nargs="*", default=None,
                    help="subset of densities to process (e.g. 0.12 0.16); default all")
    ap.add_argument("--moving-eps", type=float, default=1e-4,
                    help="per-step displacement below which the robot is 'not moving'")
    ap.add_argument("--timeout-frac", type=float, default=0.9,
                    help="fraction of horizon a non-success must keep moving to count "
                         "as timeout (else collision/fall)")
    args = ap.parse_args()

    dens_dirs = _find_density_dirs(args.eval_dir)
    if not dens_dirs:
        raise SystemExit(f"No per-density subdirs found under {args.eval_dir}")
    if args.densities:
        want = set(d.replace("_", ".") for d in args.densities)
        dens_dirs = {k: v for k, v in dens_dirs.items() if k in want}

    out = {}
    for dstr in sorted(dens_dirs, key=float):
        out[dstr] = decompose_density(dens_dirs[dstr], args.moving_eps, args.timeout_frac)
        o = out[dstr]
        if "outcomes" in o:
            ts = o["timeout_path_stretch"]
            hr = o["timeout_heading_residual_rad"]
            print(f"d={dstr}: {o['outcomes']}  "
                  f"timeout_stretch={ts['mean']:.2f} (n={ts['n']}) "
                  if ts else f"d={dstr}: {o['outcomes']}  (no timeouts) ", end="")
            print(f"heading_res={hr['mean']:.3f}rad" if hr else "")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=2)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
