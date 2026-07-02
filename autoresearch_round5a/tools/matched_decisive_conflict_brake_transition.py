"""matched_decisive_conflict_brake_transition.py

Matched-entry-state, action-conditioned DECISIVE-CONFLICT transition metric,
compared ACROSS the arms of a sweep (depth / recipe / architecture / reward).

The reusable primitive (per kkanbu, d10-B4 register): pin each episode's decisive
near-contact conflict frame, measure the commanded braking during the approach to
it, then compare P(terminal outcome) and mean commanded-brake ACROSS ARMS at
HELD-FIXED (closing tier, local-density tier). This is what separates an INVERTED-U
behavioral signal from a monotone story, and the danger-endogenous P(outcome|brake)
confound-check guards against reading a reflex that is TRIGGERED BY the danger as if
it CAUSED the outcome. Distinct from the existing brake tools:
  - sustained_vs_peak_realized_decel.py  -> REALIZED decel physics (frozen-loco ceiling)
  - gate_conditioned_commanded_vs_realized_brake.py -> commanded-vs-realized on a firing gate
  - clearance_stratified_margin_thinning_vs_window_slide.py -> paired per-quintile margin
None of those give the matched-entry, action-conditioned, cross-arm braking-transition.

Method (per episode, geometry only -- no re-eval, no checkpoint reload):
  * Read the standard V5 main.py-evaluate arrays: trajectories.npy, commands.npy,
    goal_positions.npy, steps_to_goal.npy, obstacle_positions.npy.
  * Classify terminal outcome geometrically (success / collision / timeout), calibrated
    against the evaluator aggregates (see per_episode_geometric_outcome_classifier.py).
  * DECISIVE conflict = global minimum-clearance frame t_min (episodes whose closest
    approach never comes within --near-thresh are dropped -- no genuine conflict).
  * Over the approach window [t_min-W, t_min]: entry_clearance, mean approach-closing
    speed toward the nearest obstacle, local obstacle count within --local-radius,
    commanded_brake = drop in commanded planar speed during the approach, and the
    post-conflict mean commanded speed (hover / stall signature).

Reports:
  (a) MATCHED-bin cross-arm table: for each (closing tier, local-density tier) with
      >= --min-cell conflicts in every arm, P(succ/coll/tout) and mean commanded-brake
      per arm -> reveals whether the braking reflex is monotone / inverted-U / flat in
      the swept knob at held-fixed geometry.
  (b) P(outcome | commanded_brake) pooled across arms (high-closing conflicts) ->
      danger-endogeneity confound check.
  (c) Post-conflict speed by outcome & arm -> over-braking-into-boxed-in-hover vs
      clean thread-through.

INPUT:  --arms 'label:glob' [ 'label:glob' ... ]   (glob expands to per-seed single-density
        intensity_<d> dirs; seeds are pooled within an arm). Order defines the sweep axis.
OUTPUT: --output <json>  (structured records + all three report blocks)

Example (d10-B4 correction-depth sweep, delta=0.16, 3 seeds pooled):
  python matched_decisive_conflict_brake_transition.py \
    --arms 'r8:/.../d10/B4/eval/seed_*/rounds_8/density/intensity_0_16' \
           'r16:/.../d10/B4/eval/seed_*/rounds_16/density/intensity_0_16' \
           'r24:/.../d10/B4/eval/seed_*/rounds_24/density/intensity_0_16' \
    --output brake_transition.json

NOTE: falls are NOT geometrically separable from collisions (both are contact); read
fall_rate from metrics.json if that split matters. Geometry-only; CPU; no GPU.
"""
import argparse, glob, json, os
import numpy as np

REQUIRED = ["trajectories.npy", "commands.npy", "goal_positions.npy",
            "steps_to_goal.npy", "obstacle_positions.npy"]


def _episode_conflicts(bundle_dir, dt, contact, window, near_thresh,
                       local_radius, goal_radius, ep_len, post_frames):
    """One single-density intensity_<d> dir -> list of decisive-conflict records."""
    paths = {f: os.path.join(bundle_dir, f) for f in REQUIRED}
    if not all(os.path.exists(p) for p in paths.values()):
        return []
    traj = np.load(paths["trajectories.npy"])
    cmd = np.load(paths["commands.npy"])
    goal = np.load(paths["goal_positions.npy"])
    s2g = np.load(paths["steps_to_goal.npy"]).astype(int)
    obst = np.load(paths["obstacle_positions.npy"])
    recs = []
    for e in range(traj.shape[0]):
        T = traj[e]; c = cmd[e]; g = goal[e]
        obs = obst[e]
        obs = obs[(np.abs(obs[:, 0]) < 20) & (np.abs(obs[:, 1]) < 20)]
        if obs.shape[0] == 0:
            continue
        step = int(s2g[e]); H = max(min(step, ep_len), 2)
        pos = T[:H + 1]
        d = np.linalg.norm(pos[:, None, :] - obs[None, :, :], axis=2)
        nn = d.argmin(axis=1)
        dnn = d[np.arange(H + 1), nn]
        vel = (pos[1:] - pos[:-1]) / dt
        to_nn = obs[nn[:H]] - pos[:H]
        u = to_nn / (np.linalg.norm(to_nn, axis=1, keepdims=True) + 1e-6)
        closing = np.sum(vel * u, axis=1)
        cspd = np.linalg.norm(c[:H, :2], axis=1)
        final = T[step] if step <= ep_len else T[-1]
        d_final = float(np.linalg.norm(final - g))
        success = d_final < goal_radius and step < ep_len
        min_obs = float(dnn[:H].min())
        collided = (not success) and (min_obs < contact)
        outcome = "success" if success else ("collision" if collided else "timeout")
        tmin = int(np.argmin(dnn[:H]))
        if dnn[tmin] > near_thresh:      # no genuine near-contact conflict
            continue
        a0 = max(tmin - window, 0)
        entry_clear = float(dnn[a0])
        appr_closing = float(closing[a0:tmin + 1].mean()) if tmin > a0 else float(closing[a0])
        lobst = int((np.linalg.norm(obs - pos[tmin], axis=1) < local_radius).sum())
        win = cspd[a0:min(tmin + 10, H)]
        brake = float(cspd[a0] - win.min()) if win.size else 0.0
        post = cspd[tmin:min(tmin + post_frames, H)]
        post_speed = float(post.mean()) if post.size else float("nan")
        recs.append(dict(outcome=outcome, entry_clear=entry_clear,
                         appr_closing=appr_closing, lobst=lobst, brake=brake,
                         min_clear=float(dnn[tmin]), post_speed=post_speed))
    return recs


def collect_arm(glob_pattern, **kw):
    dirs = sorted(glob.glob(glob_pattern))
    recs = []
    for d in dirs:
        recs += _episode_conflicts(d, **kw)
    return recs, dirs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", required=True,
                    help="One or more 'label:glob' specs; glob expands to per-seed "
                         "single-density intensity_<d> dirs (seeds pooled). Order = sweep axis.")
    ap.add_argument("--output", required=True, help="Output JSON path.")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--contact", type=float, default=0.6,
                    help="Center-to-center collision radius (robot 0.3 + obstacle 0.3).")
    ap.add_argument("--goal-radius", type=float, default=0.5)
    ap.add_argument("--near-thresh", type=float, default=1.0,
                    help="Min-clearance above which an episode has no decisive conflict.")
    ap.add_argument("--window", type=int, default=40, help="Approach window length (frames).")
    ap.add_argument("--local-radius", type=float, default=2.0,
                    help="Radius for the local obstacle count at the conflict.")
    ap.add_argument("--post-frames", type=int, default=150,
                    help="Frames after t_min to average for the hover signature.")
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--closing-tiers", default="0.05,0.2",
                    help="Two cut points for tangential/mild/high closing tiers.")
    ap.add_argument("--obst-tiers", default="3,6",
                    help="Two cut points (counts) for sparse/medium/dense local geometry.")
    ap.add_argument("--min-cell", type=int, default=12,
                    help="Min conflicts per arm to report a matched (closing,obst) cell.")
    ap.add_argument("--brake-edges", default="0,0.2,0.4,0.7,1.2,3.0",
                    help="Bin edges for P(outcome|brake).")
    args = ap.parse_args()

    kw = dict(dt=args.dt, contact=args.contact, window=args.window,
              near_thresh=args.near_thresh, local_radius=args.local_radius,
              goal_radius=args.goal_radius, ep_len=args.episode_length,
              post_frames=args.post_frames)

    arms = []          # ordered list of labels
    data = {}          # label -> records
    src = {}           # label -> resolved dirs
    for spec in args.arms:
        if ":" not in spec:
            raise SystemExit(f"--arms entry must be 'label:glob', got {spec!r}")
        label, pat = spec.split(":", 1)
        recs, dirs = collect_arm(pat, **kw)
        arms.append(label); data[label] = recs; src[label] = dirs

    ct_lo, ct_hi = (float(x) for x in args.closing_tiers.split(","))
    ot_lo, ot_hi = (float(x) for x in args.obst_tiers.split(","))
    def ctier(x): return 0 if x < ct_lo else (1 if x < ct_hi else 2)
    def otier(x): return 0 if x <= ot_lo else (1 if x <= ot_hi else 2)
    outcomes = ["success", "collision", "timeout"]

    def pvec(cell):
        n = len(cell)
        return {o: round(sum(x["outcome"] == o for x in cell) / n, 3) for o in outcomes} if n else {}

    report = {"arms": arms, "source_dirs": src, "params": vars(args)}

    # counts
    counts = {}
    for a in arms:
        n = len(data[a])
        counts[a] = dict(n_conflicts=n,
                         outcomes={o: sum(x["outcome"] == o for x in data[a]) for o in outcomes},
                         mean_brake=round(float(np.mean([x["brake"] for x in data[a]])), 4) if n else None,
                         mean_min_clear=round(float(np.mean([x["min_clear"] for x in data[a]])), 4) if n else None)
    report["counts"] = counts
    print("=== decisive-conflict counts (episodes with min_clear < near-thresh) ===")
    for a in arms:
        print(f" {a}: n={counts[a]['n_conflicts']}  {counts[a]['outcomes']}  "
              f"mean_brake={counts[a]['mean_brake']}")

    # (a) matched-bin cross-arm
    matched = []
    print("\n=== (a) MATCHED-bin cross-arm outcome + commanded brake ===")
    for ct in (0, 1, 2):
        for ot in (0, 1, 2):
            cells = {a: [x for x in data[a]
                         if ctier(x["appr_closing"]) == ct and otier(x["lobst"]) == ot]
                     for a in arms}
            ns = {a: len(cells[a]) for a in arms}
            if min(ns.values()) < args.min_cell:
                continue
            row = dict(closing_tier=ct, obst_tier=ot, n=ns,
                       P={a: pvec(cells[a]) for a in arms},
                       mean_brake={a: round(float(np.mean([x["brake"] for x in cells[a]])), 4) for a in arms})
            matched.append(row)
            nstr = "/".join(str(ns[a]) for a in arms)
            bstr = "/".join(str(row["mean_brake"][a]) for a in arms)
            print(f" closing{ct} obst{ot} n[{nstr}]  "
                  + "  ".join(f"{a}{tuple(row['P'][a][o] for o in outcomes)}" for a in arms)
                  + f"  brake[{bstr}]")
    report["matched_bins"] = matched

    # (b) P(outcome | commanded brake) pooled, high-closing conflicts
    edges = [float(x) for x in args.brake_edges.split(",")]
    allhi = [x for a in arms for x in data[a] if x["appr_closing"] > 0.1]
    bbins = []
    print("\n=== (b) P(outcome | commanded brake), high-closing (appr_closing>0.1) pooled ===")
    for i in range(len(edges) - 1):
        cell = [x for x in allhi if edges[i] <= x["brake"] < edges[i + 1]]
        if len(cell) < 15:
            continue
        row = dict(lo=edges[i], hi=edges[i + 1], n=len(cell), P=pvec(cell))
        bbins.append(row)
        print(f" brake[{edges[i]:.1f},{edges[i+1]:.1f}) n={len(cell)}  {row['P']}")
    report["brake_conditioned"] = bbins

    # (c) post-conflict hover signature by outcome & arm
    hover = {}
    print("\n=== (c) post-conflict mean commanded speed (hover signature) by outcome & arm ===")
    for a in arms:
        row = {}
        line = f" {a}: "
        for o in outcomes:
            vals = [x["post_speed"] for x in data[a]
                    if x["outcome"] == o and not np.isnan(x["post_speed"])]
            if vals:
                row[o] = dict(mean=round(float(np.mean(vals)), 4), n=len(vals))
                line += f"{o}={row[o]['mean']}(n{len(vals)}) "
            else:
                row[o] = None; line += f"{o}=NA "
        hover[a] = row
        print(line)
    report["hover_by_outcome"] = hover

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
