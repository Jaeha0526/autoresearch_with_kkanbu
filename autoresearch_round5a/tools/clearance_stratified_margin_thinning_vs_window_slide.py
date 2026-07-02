#!/usr/bin/env python3
"""clearance_stratified_margin_thinning_vs_window_slide.py

Champion-validation probe: is a two-arm success gain a REAL margin mechanism
(the intervention thins the low-clearance knife-edge tail, robot enters obstacle
proximity slower / with more clearance) or a DISTRIBUTIONAL WINDOW-SLIDE (the
whole clearance distribution translates, including already-comfortable episodes)?

Distinct from knife_edge_margin_flip_contrast.py (which runs a distributional
knife-edge-MASS / mean-shift test) and paired_episode_kinematic_contrast.py
(which contrasts only the outcome-flip set): this tool does the PAIRED PER-QUINTILE
INTERVENTION-DELTA LOCALIZATION. On byte-identical eval layouts (episode index i =
same scene across arms) it bins every episode by its BASELINE (arm-a) min-clearance
quintile and reports, per bin, the paired change in min-clearance and in
speed-at-min-clearance from arm-a -> arm-b, plus the outcome-flip counts and the
"silence check" on comfortable episodes.

  * REAL MECHANISM signature: Δclearance and Δspeed concentrate in the LOW-clearance
    (knife-edge) bins and collapse to ~0 in the comfortable bins (structurally
    silent where no intervention is warranted); the collision->success flips are
    exactly the episodes whose entry geometry (clearance up, speed down) changed.
  * WINDOW-SLIDE signature: the whole distribution (incl. comfortable bins) shifts,
    and flips are NOT localized to geometry-changed episodes.

Geometry only (NO eval re-run, NO obs/LIDAR needed): min-clearance = running min
center-distance to nearest non-padding obstacle over the active trajectory;
speed-at-min = finite-difference realized speed at that step; collision boundary =
robot_r + obstacle_r.

INPUT (per arm): a dir containing either
  density/intensity_<DEN>/{trajectories,obstacle_positions,steps_to_goal}.npy   OR
  seed_<S>/<...>/density/intensity_<DEN>/...   (auto-detected + pooled over seeds).
OUTPUT: --output JSON (per-quintile Δ table, flip sets, silence check) + optional
  --plot joint-density PNG (clearance x speed-at-min, colored by outcome, per arm).

Applicable when: validating whether ANY two-arm navigation success gain
(inference-time filter, retrained policy, reward change) on fixed V5 layouts is a
genuine low-margin-tail mechanism vs a population window-slide — the load-bearing
"is this champion real?" question for a mechanism write-up.

Usage:
  python clearance_stratified_margin_thinning_vs_window_slide.py \
      --eval-a <baseline_root> --eval-b <candidate_root> \
      --density 0.16 --output out.json [--plot out.png] \
      [--obstacle-r 0.3] [--robot-r 0.3] [--sentinel 100] [--ctrl-dt 0.02] \
      [--episode-length 3000]
"""
import argparse, glob, json, os
import numpy as np


def _find_density_dirs(root, den_tag):
    """Return list of intensity_<den> dirs under root (pooling seed_* if present)."""
    direct = os.path.join(root, "density", f"intensity_{den_tag}")
    if os.path.isdir(direct):
        return [direct]
    hits = sorted(glob.glob(os.path.join(root, "**", "density", f"intensity_{den_tag}"),
                            recursive=True))
    return hits


def _episode_geom(traj, obst, ctrl_dt, sentinel):
    o = obst[np.abs(obst[:, 0]) < sentinel]
    if len(o) == 0:
        return np.nan, np.nan
    mv = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    moving = np.where(mv > 1e-4)[0]
    last = (moving.max() + 2) if len(moving) else 2
    last = min(last, traj.shape[0])
    t = traj[:last]
    d = np.linalg.norm(t[:, None, :] - o[None, :, :], axis=2).min(axis=1)
    k = int(np.argmin(d))
    kk = min(max(k, 1), t.shape[0] - 1)
    speed = float(np.linalg.norm((t[kk] - t[kk - 1]) / ctrl_dt))
    return float(d[k]), speed


def _load_arm(root, den_tag, ctrl_dt, sentinel, eplen):
    clr, spd, succ = [], [], []
    dirs = _find_density_dirs(root, den_tag)
    if not dirs:
        raise FileNotFoundError(f"no intensity_{den_tag} under {root}")
    for d in dirs:
        tr = np.load(os.path.join(d, "trajectories.npy"))
        ob = np.load(os.path.join(d, "obstacle_positions.npy"))
        st = np.load(os.path.join(d, "steps_to_goal.npy"))
        for i in range(tr.shape[0]):
            c, s = _episode_geom(tr[i], ob[i], ctrl_dt, sentinel)
            clr.append(c); spd.append(s); succ.append(bool(st[i] < eplen))
    return np.array(clr), np.array(spd), np.array(succ), dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-a", required=True, help="baseline arm root")
    ap.add_argument("--eval-b", required=True, help="candidate arm root")
    ap.add_argument("--density", default="0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--obstacle-r", type=float, default=0.3)
    ap.add_argument("--robot-r", type=float, default=0.3)
    ap.add_argument("--sentinel", type=float, default=100.0)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--nquintiles", type=int, default=5)
    a = ap.parse_args()
    den_tag = a.density.replace(".", "_")
    coll_thr = a.obstacle_r + a.robot_r

    ca, sa, oa, da = _load_arm(a.eval_a, den_tag, a.ctrl_dt, a.sentinel, a.episode_length)
    cb, sb, ob, db = _load_arm(a.eval_b, den_tag, a.ctrl_dt, a.sentinel, a.episode_length)
    assert len(ca) == len(cb), f"arm episode counts differ ({len(ca)} vs {len(cb)}); pairing broken"
    N = len(ca)

    qs = np.quantile(ca, np.linspace(0, 1, a.nquintiles + 1))
    bins = []
    for k in range(a.nquintiles):
        lo, hi = qs[k], qs[k + 1]
        m = (ca >= lo) & (ca < hi) if k < a.nquintiles - 1 else (ca >= lo) & (ca <= hi)
        if m.sum() == 0:
            continue
        bins.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()),
                         d_clearance=float((cb[m] - ca[m]).mean()),
                         d_speed_at_min=float((sb[m] - sa[m]).mean()),
                         succ_a=float(oa[m].mean()), succ_b=float(ob[m].mean())))

    flip_win = (~oa) & ob      # a-fail -> b-success
    flip_lose = oa & (~ob)     # a-success -> b-fail
    comfy = ca > np.quantile(ca, 0.6)
    out = dict(
        density=a.density, n_paired=N,
        collision_boundary_center_dist=coll_thr,
        success_a=float(oa.mean()), success_b=float(ob.mean()),
        mean_clearance_a=float(ca.mean()), mean_clearance_b=float(cb.mean()),
        median_clearance_a=float(np.median(ca)), median_clearance_b=float(np.median(cb)),
        quintiles=bins,
        flips=dict(
            fail_to_success=int(flip_win.sum()), success_to_fail=int(flip_lose.sum()),
            fail_to_success_clearance_a=float(ca[flip_win].mean()) if flip_win.sum() else None,
            fail_to_success_clearance_b=float(cb[flip_win].mean()) if flip_win.sum() else None,
            fail_to_success_speed_a=float(sa[flip_win].mean()) if flip_win.sum() else None,
            fail_to_success_speed_b=float(sb[flip_win].mean()) if flip_win.sum() else None,
        ),
        silence_check_comfortable=dict(
            n=int(comfy.sum()),
            d_clearance=float((cb[comfy] - ca[comfy]).mean()),
            d_speed_at_min=float((sb[comfy] - sa[comfy]).mean()),
        ),
        verdict_hint=("mechanism if d_clearance/d_speed localize to low bins and "
                      "silence_check ~0; window-slide if comfortable bins also shift"),
        arm_a_dirs=da, arm_b_dirs=db,
    )
    with open(a.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ["density", "n_paired", "success_a", "success_b",
                       "mean_clearance_a", "mean_clearance_b", "quintiles",
                       "flips", "silence_check_comfortable"]}, indent=2))

    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 6), dpi=100, sharex=True, sharey=True)
        for ax, c, s, o, lab in [(axs[0], ca, sa, oa, "arm-a (baseline)"),
                                 (axs[1], cb, sb, ob, "arm-b (candidate)")]:
            ax.scatter(c[o], s[o], c="tab:green", s=18, label="success", alpha=.7)
            ax.scatter(c[~o], s[~o], c="tab:red", s=26, marker="x", label="fail")
            ax.axvline(coll_thr, color="k", ls="--", lw=.8)
            ax.set_title(lab); ax.set_xlabel("min center-dist to obstacle (m)")
            ax.legend(fontsize=8)
        axs[0].set_ylabel("realized speed at min-clearance (m/s)")
        fig.suptitle(f"knife-edge quadrant (low clearance x high speed) — density {a.density}")
        fig.tight_layout(); fig.savefig(a.plot)
        print(f"saved plot {a.plot}")


if __name__ == "__main__":
    main()
