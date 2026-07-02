"""Braking-primitive / commit-law diagnostic for a V5 density-sweep eval dir.

Purpose
-------
Tests whether a navigation policy has a BRAKING/CAUTION primitive — i.e. does it
slow its forward speed as obstacles approach, or does it run a fixed brakeless
"commit law" that plows forward at cruising speed into clutter? This is the core
mechanism question behind the high-density (δ=0.12/0.16) collision ceiling in
Round 5b: levers that only broaden exploration (entropy, obs-noise) cannot crack a
contact-limited cell if the policy never decelerates; only structural perception or
an explicit braking/clearance reward installs the missing primitive.

Two complementary, paradigm-agnostic metrics per density:

  (A) BRAKE RATIO  = mean_realized_speed(nearest-obstacle < `near` m)
                   / mean_realized_speed(nearest-obstacle > `far` m).
      Plus the proximity↔speed Pearson correlation over subsampled timesteps.
      >1 / corr>=0  => density-blind, brakeless (speeds up or holds near clutter).
      <1 / corr>0   => slows down as obstacles approach (braking primitive present).

  (B) PRE-EVENT DECEL RATIO at each episode's closest-approach point =
      mean_speed(final <0.2s before contact) / mean_speed(approach 0.6-1.0s before).
      >=1 => commits forward into contact (no braking); <1 => decelerates on approach.
      Reported split by outcome: collision-ending failures vs successes (which pass
      their tightest gap). A telling signature: success vs collision separated by
      tightest-gap WIDTH (geometry), not by decel behavior (caution).

Input
-----
--eval-dir : a seed's density-sweep dir containing intensity_<d>/ subdirs, each with
             commands.npy / trajectories.npy / obstacle_positions.npy /
             goal_positions.npy (the `main.py evaluate` per-density layout).
--densities : comma list of intensity tags to probe (default "0.12,0.16"); "all"
              scans every intensity_* present.
--output : JSON path for the per-density metric rows.
Tunables: --near (1.0), --far (3.0), --success-radius (0.6), --collision-clr (0.66),
          --pad-thresh (-999.0), --ctrl-dt (0.02).

Output
------
JSON {density: {brake_ratio, prox_speed_corr, decel_collision, decel_success,
min_clr_collision, min_clr_success, n_collision, n_success, ...}} + printed tables.
CPU-only, seconds per density.

Applicable when
---------------
Diagnosing WHY a density-sweep success curve plateaus/collapses at high density for
ANY paradigm (pure_rl / privileged_rl / pil_* / offline_rl) — distinguishes a
brakeless density-blind commit law (entropy/obs-noise levers can't fix) from a
caution-capable policy. Schema dependency: the per-intensity .npy episode arrays.
"""
import argparse, glob, json, os
import numpy as np


def epi_len(traj):
    d = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    mv = d > 1e-4
    return int(np.max(np.where(mv)[0])) + 1 if mv.any() else 1


def active(ob, pad):
    return ob[ob[:, 0] > pad]


def win_speed(pos, a, b, dt):
    a = max(1, a); b = min(len(pos) - 1, b)
    if b <= a:
        return np.nan
    return float(np.mean(np.linalg.norm(np.diff(pos[a:b + 1], axis=0), axis=1)) / dt)


def probe_density(dd, args):
    cmd = np.load(f"{dd}/commands.npy"); traj = np.load(f"{dd}/trajectories.npy")
    obst = np.load(f"{dd}/obstacle_positions.npy"); goal = np.load(f"{dd}/goal_positions.npy")
    dt = args.ctrl_dt
    # (A) speed-vs-proximity
    allprox, allspd = [], []
    W = 5
    for i in range(traj.shape[0]):
        T = epi_len(traj[i]); pos = traj[i, :T + 1]; ob = active(obst[i], args.pad_thresh)
        if len(ob) == 0 or len(pos) < 2 * W + 2:
            continue
        idx = np.arange(W, len(pos) - W - 1, 3)
        if len(idx) == 0:
            continue
        p = pos[idx]
        prox = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2).min(axis=1)
        spd = np.linalg.norm(pos[idx + W] - pos[idx - W], axis=1) / (2 * W * dt)
        allprox.append(prox); allspd.append(spd)
    prox = np.concatenate(allprox) if allprox else np.array([])
    spd = np.concatenate(allspd) if allspd else np.array([])
    near = spd[prox < args.near]; far = spd[prox > args.far]
    brake_ratio = float(np.mean(near) / np.mean(far)) if len(near) and len(far) else float("nan")
    corr = float(np.corrcoef(prox, spd)[0, 1]) if len(prox) > 2 else float("nan")
    # (B) pre-event decel ratio
    grp = {"collision": {"app": [], "fin": [], "clr": []},
           "success": {"app": [], "fin": [], "clr": []}}
    for i in range(traj.shape[0]):
        T = epi_len(traj[i]); pos = traj[i, :T + 1]; ob = active(obst[i], args.pad_thresh)
        if len(ob) == 0 or len(pos) < 55:
            continue
        dmat = np.linalg.norm(pos[:, None, :] - ob[None, :, :], axis=2).min(axis=1)
        k = int(np.argmin(dmat)); minclr = float(dmat[k])
        if k < 50:
            continue
        app = win_speed(pos, k - 50, k - 30, dt); fin = win_speed(pos, k - 10, k, dt)
        if np.isnan(app) or np.isnan(fin) or app < 1e-3:
            continue
        is_s = np.linalg.norm(pos[-1] - goal[i]) < args.success_radius
        g = "success" if is_s else ("collision" if minclr < args.collision_clr else None)
        if g is None:
            continue
        grp[g]["app"].append(app); grp[g]["fin"].append(fin); grp[g]["clr"].append(minclr)
    out = {"brake_ratio": brake_ratio, "prox_speed_corr": corr,
           "mean_speed_near": float(np.mean(near)) if len(near) else float("nan"),
           "mean_speed_far": float(np.mean(far)) if len(far) else float("nan")}
    for g in ["collision", "success"]:
        a, f, c = grp[g]["app"], grp[g]["fin"], grp[g]["clr"]
        out[f"n_{g}"] = len(a)
        out[f"decel_{g}"] = (float(np.mean(f)) / float(np.mean(a))) if a else float("nan")
        out[f"approach_{g}"] = float(np.mean(a)) if a else float("nan")
        out[f"final_{g}"] = float(np.mean(f)) if f else float("nan")
        out[f"min_clr_{g}"] = float(np.mean(c)) if c else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--densities", default="0.12,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--near", type=float, default=1.0)
    ap.add_argument("--far", type=float, default=3.0)
    ap.add_argument("--success-radius", type=float, default=0.6)
    ap.add_argument("--collision-clr", type=float, default=0.66)
    ap.add_argument("--pad-thresh", type=float, default=-999.0)
    ap.add_argument("--ctrl-dt", type=float, default=0.02)
    args = ap.parse_args()

    if args.densities.strip().lower() == "all":
        dds = sorted(glob.glob(os.path.join(args.eval_dir, "intensity_*")))
    else:
        dds = []
        for t in args.densities.split(","):
            tag = "intensity_" + t.strip().replace(".", "_")
            dds.append(os.path.join(args.eval_dir, tag))
    results = {}
    print(f"{'delta':>6} {'brakeR':>7} {'corr':>6} | "
          f"{'decel_C':>8} {'decel_S':>8} {'clr_C':>6} {'clr_S':>6} {'nC':>3} {'nS':>3}")
    for dd in dds:
        if not os.path.exists(f"{dd}/commands.npy"):
            print(f"  (skip {os.path.basename(dd)}: no commands.npy)"); continue
        tag = os.path.basename(dd).replace("intensity_", "")
        dv = float(tag.replace("_", "."))
        r = probe_density(dd, args); results[f"{dv}"] = r
        print(f"{dv:>6.3f} {r['brake_ratio']:>7.3f} {r['prox_speed_corr']:>6.3f} | "
              f"{r['decel_collision']:>8.3f} {r['decel_success']:>8.3f} "
              f"{r['min_clr_collision']:>6.3f} {r['min_clr_success']:>6.3f} "
              f"{r['n_collision']:>3} {r['n_success']:>3}")
    json.dump(results, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
