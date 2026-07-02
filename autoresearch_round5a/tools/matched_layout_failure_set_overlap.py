#!/usr/bin/env python3
"""matched_layout_failure_set_overlap.py

Discriminator for a single-axis sweep (or A/B) evaluated on IDENTICAL layouts: is a flat
composite across the swept knob a FIXED SHARED CEILING (the same hard layouts always fail)
or a RESCUE/RUIN BALANCE (the knob trades which layouts fail — a window-slide masquerading
as a fix)?

Requires that every arm was evaluated with the SAME eval seed at a given density, so
episode i is the SAME goal+obstacle layout across arms (the tool verifies this and warns on
mismatch). For each arm it labels every episode:
  - success : trajectory reaches within --goal-radius of the goal (reproduces the V5
              evaluator's success_rate exactly),
  - failure mode: collision (trajectory freezes with terminal surface-clearance < --contact-dist
              to the nearest obstacle) vs fall/other (frozen far from any obstacle / never
              reached — in a zero-real-timeout env this 'far-frozen' bucket is a clean FALL
              proxy).
Then it reports, per density: per-arm failure counts (+ collision/fall split), the pairwise
Jaccard overlap of the failure sets, the CORE (fails at ALL arms) / UNION (fails at ANY arm)
ratio, the rescue/new-failure turnover from the first (baseline) arm to each other arm, and
how the failure MODE of the persistent-core layouts shifts along the swept axis.

Reading the result:
  - core/union HIGH + core fails the same WAY  -> shared coverage ceiling (knob inert on WHO fails).
  - core/union LOW + large baseline->arm turnover (rescues ~ new failures) -> rescue/ruin balance;
    a flat composite is two effects cancelling, NOT one wall. (The d10-B2 closing-speed penalty:
    core/union=0.12, 18 rescued / 9 newly-ruined-into-falls from k=0 to k=0.5, net flat.)

INPUT : --arm 'name=<...>/density' repeated (>=2). Each path is a density-sweep dir with
        intensity_<d>/ subdirs (trajectories.npy, goal_positions.npy, obstacle_positions.npy).
OUTPUT: --output JSON. First --arm is the baseline for the turnover stat.

Usage:
  python matched_layout_failure_set_overlap.py \
      --arm k0.0=<.../k_0.0/seed_1/density> --arm k0.5=<.../k_0.5/seed_1/density> \
      --arm k1.5=<.../k_1.5/seed_1/density> --arm k4.0=<.../k_4.0/seed_1/density> \
      --densities 0.16 --output overlap.json \
      [--goal-radius 0.5] [--obstacle-radius 0.3] [--contact-dist 0.65] [--sentinel -999]

Applicable when: a single-axis tuning sweep / A-B lands flat (or modestly up) and you must
tell a genuine density-invariant fix from a coverage window-slide. Requires matched eval
seeds across arms. Pair with collision_reaction_geometry_by_density.py for the per-mode
geometry of WHY the rescued/ruined layouts change outcome.
"""
import argparse, glob, json, os, re
import numpy as np


def freeze_step(p):
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    mv = np.where(d > 1e-5)[0]
    return (mv.max() + 1) if len(mv) else 0


def density_dir(eval_dir, dv):
    tag = f"intensity_{str(dv).replace('.', '_')}"
    cand = os.path.join(eval_dir, tag)
    if os.path.isdir(cand):
        return cand
    for d in glob.glob(os.path.join(eval_dir, "intensity_*")):
        m = re.search(r"intensity_(\d+)_(\d+)", os.path.basename(d))
        if m and abs(float(f"{m.group(1)}.{m.group(2)}") - dv) < 1e-6:
            return d
    return None


def per_episode(D, goal_r, obs_r, contact, sentinel):
    tr = np.load(f"{D}/trajectories.npy"); gp = np.load(f"{D}/goal_positions.npy")
    obs = np.load(f"{D}/obstacle_positions.npy")
    N = tr.shape[0]
    succ = np.zeros(N, bool); mode = np.array(["?"] * N, dtype=object)
    for ep in range(N):
        p = tr[ep]
        if np.linalg.norm(p - gp[ep], axis=1).min() < goal_r:
            succ[ep] = True; mode[ep] = "success"; continue
        t = freeze_step(p); pos = p[t] if t < len(p) else p[-1]
        ob = obs[ep]; ob = ob[ob[:, 0] > sentinel]
        clr = (np.linalg.norm(pos - ob, axis=1).min() - obs_r) if len(ob) else 9.9
        mode[ep] = "collision" if clr < contact else "fall"
    return succ, mode, gp, obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help="name=<density-sweep dir>; repeat >=2 times; first = turnover baseline")
    ap.add_argument("--output", required=True)
    ap.add_argument("--densities", default="0.16", help="comma list of densities to analyze")
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--contact-dist", type=float, default=0.65)
    ap.add_argument("--sentinel", type=float, default=-999.0)
    a = ap.parse_args()
    arms = []
    for spec in a.arm:
        name, path = spec.split("=", 1)
        arms.append((name, path))
    if len(arms) < 2:
        ap.error("need >=2 --arm entries")
    dens = [float(x) for x in a.densities.split(",") if x.strip()]
    out = {"arms": [n for n, _ in arms], "baseline": arms[0][0], "by_density": {}}
    for dv in dens:
        S = {}; M = {}; layouts = {}
        for name, path in arms:
            D = density_dir(path, dv)
            if D is None:
                raise SystemExit(f"density {dv} not found under {path}")
            S[name], M[name], gp, obs = per_episode(D, a.goal_radius, a.obstacle_radius, a.contact_dist, a.sentinel)
            layouts[name] = (gp, obs)
        ref = arms[0][0]; rgp, robs = layouts[ref]
        layout_match = {n: bool(np.allclose(layouts[n][0], rgp) and np.allclose(layouts[n][1], robs))
                        for n, _ in arms}
        if not all(layout_match.values()):
            print(f"WARNING d={dv}: layouts NOT matched across arms {layout_match} -- overlap is not on matched layouts!")
        failset = {n: set(np.where(~S[n])[0].tolist()) for n, _ in arms}
        names = [n for n, _ in arms]
        jacc = {}
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                inter = len(failset[x] & failset[y]); uni = len(failset[x] | failset[y])
                jacc[f"{x}|{y}"] = {"inter": inter, "union": uni, "jaccard": (inter / uni) if uni else 0.0}
        core = set.intersection(*failset.values()); union = set.union(*failset.values())
        core_mode = {}
        for n in names:
            c = sum(1 for e in core if M[n][e] == "collision"); f = sum(1 for e in core if M[n][e] == "fall")
            core_mode[n] = {"collision": c, "fall": f}
        base = failset[ref]; turnover = {}
        for n in names[1:]:
            turnover[n] = {"rescued_from_baseline": len(base - failset[n]),
                           "new_vs_baseline": len(failset[n] - base),
                           "persistent": len(base & failset[n])}
        out["by_density"][f"{dv}"] = {
            "layout_match": layout_match,
            "fail_counts": {n: {"fails": int((~S[n]).sum()),
                                "collision": int((M[n] == "collision").sum()),
                                "fall": int((M[n] == "fall").sum()),
                                "success": int(S[n].sum())} for n in names},
            "pairwise_jaccard": jacc,
            "core_size": len(core), "union_size": len(union),
            "core_over_union": (len(core) / len(union)) if union else 0.0,
            "core_failure_mode_by_arm": core_mode,
            "turnover_from_baseline": turnover,
            "core_layouts": sorted(core),
        }
        r = out["by_density"][f"{dv}"]
        print(f"d={dv}: core/union={r['core_over_union']:.3f} (core={len(core)}, union={len(union)}); "
              f"turnover={turnover}")
    json.dump(out, open(a.output, "w"), indent=1)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
