"""Cross-seed behavioral-DISPERSION probe for a paired multi-seed V5 density sweep.
Promoted from d09-B1.

Question it answers
-------------------
When a paired treatment (arm B) shows a much TIGHTER cross-seed composite sd than the
control (arm A) — the classic "is this a real lift or just a VARIANCE REDUCER?" situation —
this localizes WHERE the variance reduction lives:
  (1) CROSS-SEED dispersion: std across seeds of each per-density behavioral MEAN
      (forward speed, |yaw|, command smoothness, path efficiency). A low B/A ratio = the
      treatment makes the learned CONTROL LAW more reproducible across random seeds.
  (2) WITHIN-density per-episode spread: mean over seeds of the per-episode std. If this is
      NOT reduced while (1) is, the variance reduction is seed/training-level (a reproducible
      attractor), not per-rollout uniformity.
  (3) Per-seed behavioral fingerprint table (so you can see the control-law shape shift, e.g.
      treatment steers less / commits forward more / smoother).

On d09-B1: cross-seed B/A 0.26-0.42 (much tighter) but per-episode spread B/A ~1.0 (except
smoothness) -> the lambda penalty pins the control law across seeds, it does not make each
rollout more uniform.

Input
-----
--eval-root : dir holding {arm}/{seed_token}{seed}/density/intensity_<d>/*.npy (the V5 eval layout).
--arms      : comma list of arm subdir names (default A,B).
--seeds     : comma list of seed numbers (default 1,2,3).
--seed-tmpl : per-seed subdir template, '{s}' -> seed (default 'seed_{s}').
--densities : comma list like 0_01,...,0_16 (default: auto-detect from arm/seed 1).
--output    : JSON out path.  (--success-radius/--pad-thresh configurable.)

Output
------
JSON {cross_seed, per_episode, per_seed} + printed tables. CPU-only, seconds.

Applicable when
---------------
ANY paired multi-seed density-sweep (esp. paradigm-discovery / "totally new" streams) where the
treatment's headline win is suspiciously low-variance and you must separate a competence lift from
a variance reducer. Schema dependency: the per-`intensity_*` `.npy` arrays
(commands/trajectories/goal_positions). Pair with `freeze_oscillation_failure_probe.py` to then
attribute the success delta to freeze-vs-collision.
"""
import argparse, glob, json, os
import numpy as np

BMETRICS = ["fwd_mean", "yaw_mean", "smo_mean", "eff_mean"]
EMETRICS = ["fwd_epstd", "yaw_epstd", "smo_epstd", "eff_epstd"]


def ep_len(traj_ep):
    d = np.linalg.norm(np.diff(traj_ep, axis=0), axis=1)
    moving = d > 1e-4
    return int(np.max(np.where(moving)[0])) + 1 if moving.any() else 1


def per_density(dd, succ_r):
    cmd = np.load(f"{dd}/commands.npy"); traj = np.load(f"{dd}/trajectories.npy")
    goal = np.load(f"{dd}/goal_positions.npy")
    n = cmd.shape[0]
    fwd, yawm, smo, eff = [], [], [], []
    succ = 0
    for i in range(n):
        T = ep_len(traj[i]); c = cmd[i, :T]; pos = traj[i, :T + 1]
        is_s = np.linalg.norm(pos[-1] - goal[i]) < succ_r
        succ += is_s
        if is_s:
            fwd.append(float(np.mean(c[:, 0]))); yawm.append(float(np.mean(np.abs(c[:, 2]))))
            smo.append(float(np.mean(np.abs(np.diff(c, axis=0)))))
            plen = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
            straight = float(np.linalg.norm(pos[0] - goal[i]))
            eff.append(straight / plen if plen > 0 else np.nan)
    m = lambda x: float(np.mean(x)) if len(x) else float("nan")
    s = lambda x: float(np.std(x)) if len(x) else float("nan")
    return dict(succ_pct=100 * succ / n, fwd_mean=m(fwd), fwd_epstd=s(fwd),
                yaw_mean=m(yawm), yaw_epstd=s(yawm), smo_mean=m(smo), smo_epstd=s(smo),
                eff_mean=m(eff), eff_epstd=s(eff))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--seed-tmpl", default="seed_{s}")
    ap.add_argument("--densities", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--success-radius", type=float, default=0.6)
    a = ap.parse_args()

    arms = a.arms.split(","); seeds = [int(x) for x in a.seeds.split(",")]

    def ddir(arm, s, d):
        return f"{a.eval_root}/{arm}/{a.seed_tmpl.format(s=s)}/density/intensity_{d}"

    if a.densities:
        dens = a.densities.split(",")
    else:
        probe = f"{a.eval_root}/{arms[0]}/{a.seed_tmpl.format(s=seeds[0])}/density"
        dens = sorted(os.path.basename(p).replace("intensity_", "")
                      for p in glob.glob(probe + "/intensity_*"))

    data = {arm: {d: {s: per_density(ddir(arm, s, d), a.success_radius) for s in seeds}
                  for d in dens} for arm in arms}

    x, y = arms[0], arms[1] if len(arms) > 1 else arms[0]
    cross = {}
    print(f"=== CROSS-SEED std of per-density behavioral means ({x} vs {y}; lower B/A = more reproducible) ===")
    for mt in BMETRICS:
        xv, yv = [], []
        for d in dens:
            xv.append(float(np.nanstd([data[x][d][s][mt] for s in seeds])))
            yv.append(float(np.nanstd([data[y][d][s][mt] for s in seeds])))
        xm, ym = float(np.nanmean(xv)), float(np.nanmean(yv))
        cross[mt] = dict(per_density_x=xv, per_density_y=yv, mean_x=xm, mean_y=ym,
                         ratio=ym / xm if xm > 1e-12 else float("nan"))
        print(f"  {mt:>9}: {x}={xm:.5f} {y}={ym:.5f}  {y}/{x}={cross[mt]['ratio']:.2f}")

    pe = {}
    print(f"\n=== WITHIN-density per-episode spread (mean over seeds; {x} vs {y}) ===")
    for mt in EMETRICS:
        xs, ys = [], []
        for d in dens:
            xs.append(float(np.nanmean([data[x][d][s][mt] for s in seeds])))
            ys.append(float(np.nanmean([data[y][d][s][mt] for s in seeds])))
        xm, ym = float(np.nanmean(xs)), float(np.nanmean(ys))
        pe[mt] = dict(mean_x=xm, mean_y=ym, ratio=ym / xm if xm > 1e-12 else float("nan"))
        print(f"  {mt:>9}: {x}={xm:.5f} {y}={ym:.5f}  {y}/{x}={pe[mt]['ratio']:.2f}")

    json.dump({"cross_seed": cross, "per_episode": pe, "per_seed": data,
               "arms": arms, "seeds": seeds, "densities": dens},
              open(a.output, "w"), indent=2, default=float)
    print("\nwrote", a.output)


if __name__ == "__main__":
    main()
