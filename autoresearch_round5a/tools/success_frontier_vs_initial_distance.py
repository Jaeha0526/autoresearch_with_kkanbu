#!/usr/bin/env python
"""success_frontier_vs_initial_distance.py

Is a swept hyperparameter moving the SUCCESS FRONTIER, or only sliding the
operating point along a fixed one? Reports success rate binned by INITIAL
distance-to-goal (|start - goal|), per arm, per density. If the curve is
~identical across arms (knob-invariant), the swept scalar cannot move the
frontier — success is gated by start distance, a fixed property — which is the
signature of a scalar lever sliding the operating point rather than adding
competence.

Success is inferred per episode: reached the goal (steps_to_goal < episode_len
AND min distance-to-goal < --goal-radius).

Applicable when: a single-axis sweep comes back flat/structureless and you want
to prove the flatness is a fixed frontier (not just aggregate noise) — a general
knob-invariance control for any velocity-output stream.

Usage:
  python success_frontier_vs_initial_distance.py \
      --eval-dirs <armA_root> <armB_root> ... [--labels a b ...] \
      [--densities 0.16 0.12] [--goal-radius 0.6] [--output out.json]
"""
import argparse, json, numpy as np
import _nav_eval_common as C

DBINS = [0, 5, 10, 15, 20, 25, 1e9]; DLAB = ["0-5", "5-10", "10-15", "15-20", "20-25", "25+"]


def analyze_arm(roots, densities, goal_r):
    out = {}
    for dens in densities:
        binned = {i: [0, 0] for i in range(6)}; tot = [0, 0]
        for root in roots:
            for arm in C.find_arm_dirs(root):
                d = C.load_intensity(arm, dens)
                if d is None:
                    continue
                d0 = np.linalg.norm(d["traj"][:, 0, :] - d["goal"], axis=1)
                reached = C.reached_mask(d["traj"], d["goal"], d["s2g"], d["T"], goal_r)
                for e in range(len(d0)):
                    b = min(np.digitize(d0[e], DBINS) - 1, 5)
                    binned[b][0] += int(reached[e]); binned[b][1] += 1
                    tot[0] += int(reached[e]); tot[1] += 1
        out[dens] = dict(
            by_initial_distance={DLAB[i]: (100.0 * binned[i][0] / binned[i][1] if binned[i][1] else None)
                                 for i in range(6)},
            n_by_bin={DLAB[i]: binned[i][1] for i in range(6)},
            overall_success=(100.0 * tot[0] / tot[1] if tot[1] else None), n=tot[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--densities", nargs="*", default=C.DEFAULT_DENSITIES)
    ap.add_argument("--goal-radius", type=float, default=0.6)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    labels = a.labels or [f"arm{i}" for i in range(len(a.eval_dirs))]
    res = {lab: analyze_arm([root], a.densities, a.goal_radius) for lab, root in zip(labels, a.eval_dirs)}
    for dens in a.densities:
        print(f"\n=== density {dens}: success rate vs INITIAL distance-to-goal ===")
        print(f"{'label':>12} | " + " ".join(f"{l:>6}" for l in DLAB) + " | overall")
        for lab in labels:
            r = res[lab].get(dens)
            if not r: continue
            cells = " ".join((f"{r['by_initial_distance'][l]:5.0f}%" if r['by_initial_distance'][l] is not None else "   -- ") for l in DLAB)
            print(f"{lab:>12} | {cells} | {r['overall_success']:.1f}% (n={r['n']})")
    if a.output:
        json.dump(res, open(a.output, "w"), indent=2); print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
