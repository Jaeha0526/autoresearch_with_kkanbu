"""Collision-vs-success approach-speed / local-pocket discriminator for a V5
density-sweep eval.

Purpose
-------
For a COLLISION-DOMINATED residual (0% timeout, failures are contacts), decide
WHETHER that residual is:
  (A) SPEED/BRAKE-addressable -- the policy collides because it approaches the
      contact FAST and fails to decelerate (it succeeds through comparable gaps
      only when it approaches SLOWLY); the lever is a decelerate-near-contact /
      braking reward or a forward-speed cap / collision-penalty raise; OR
  (B) a SPATIAL perception / gap-selection limit -- collisions happen in
      markedly DENSER local obstacle pockets where no viable gap exists; the
      lever is perception / spatial resolution (e.g. global-attention), not
      reward-shaping.

For each episode at the chosen density it classifies success vs collision from
the closest-approach geometry, then at each episode's closest-approach point
measures (a) the APPROACH forward-command (mean over the last K active steps)
and (b) the LOCAL obstacle count within a radius. It compares collision vs
success episodes and prints the two discriminators:
  * approach-speed gap (collision - success forward-command): large positive =>
    speed/brake lever (A);
  * local-density gap (collision - success obstacle count): large positive =>
    perception/gap-selection lever (B).

Provenance
----------
Promoted from privileged_rl-B2 (THE round champion) Turn 3. There, at delta0.16
across 3 seeds (68 collisions / 232 successes): approach-speed gap +0.84
(collision fwd median +1.03 vs success -1.28) with only a +0.52 local-density
gap => the residual was DOMINANTLY speed/brake-addressable (already covered by
the d10 braking-reward and d11 speed-cap experiments), with a small secondary
perception component => TERMINAL for privileged_rl reward-shaping.

Input
-----
--eval-dir : ONE seed's density-sweep dir (contains intensity_<d>/ subdirs),
             OR pass --multi-glob to average several seeds' dirs.
--delta    : which density to analyze (default 0.16, the OOD tail).
--success-radius / --collision-thresh / --local-radius / --approach-steps :
             geometry knobs (defaults 0.6 / 0.65 / 1.5 m / 20 steps).
--output   : JSON path.

Schema dependency: the per-intensity_<d>/ .npy arrays commands (N,T,3),
trajectories (N,T+1,2), obstacle_positions (N,M,2), goal_positions (N,2), with a
large-negative obstacle padding sentinel (--pad-thresh, default -999). CPU, seconds.

Applicable when
---------------
Any density-sweep eval whose high-density failure budget is collision-dominated
(0% timeout) and you must decide the LEVER for the residual before recommending
a follow-up: speed/braking/collision-penalty (RL reward-shaping) vs
perception/gap-selection (architecture). Especially for reading d10/d11-style
braking/speed-cap candidates against a champion, and for the RL-vs-perception
route question at the delta0.16 ceiling.
"""
import argparse, glob, json, os
import numpy as np


def active_len(traj):
    d = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    moving = d > 1e-4
    return int(np.max(np.where(moving)[0])) + 1 if moving.any() else 1


def analyze_density_dir(dens_dir, succ_r, coll_th, local_r, K, pad):
    cmds = np.load(os.path.join(dens_dir, "commands.npy"))
    traj = np.load(os.path.join(dens_dir, "trajectories.npy"))
    obst = np.load(os.path.join(dens_dir, "obstacle_positions.npy"))
    goal = np.load(os.path.join(dens_dir, "goal_positions.npy"))
    coll = {"fwd": [], "locdens": [], "clear": []}
    succ = {"fwd": [], "locdens": [], "clear": []}
    n_s = n_c = n_o = 0
    for i in range(traj.shape[0]):
        L = active_len(traj[i])
        path = traj[i, :L + 1]
        ob = obst[i]
        ob = ob[ob[:, 0] > pad]
        if len(ob) == 0:
            continue
        reached = np.linalg.norm(path[-1] - goal[i]) < succ_r
        dm = np.linalg.norm(path[:, None, :] - ob[None, :, :], axis=2)
        mind = dm.min(axis=1)
        ca = int(np.argmin(mind))
        clear = float(mind[ca])
        locdens = int((np.linalg.norm(ob - path[ca], axis=1) < local_r).sum())
        lo = max(0, ca - K)
        fwd = float(np.mean(cmds[i, lo:ca + 1, 0]))
        if reached:
            n_s += 1
            succ["fwd"].append(fwd); succ["locdens"].append(locdens); succ["clear"].append(clear)
        elif clear < coll_th:
            n_c += 1
            coll["fwd"].append(fwd); coll["locdens"].append(locdens); coll["clear"].append(clear)
        else:
            n_o += 1
    return coll, succ, (n_s, n_c, n_o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", help="a seed density-sweep dir (intensity_<d>/ subdirs)")
    ap.add_argument("--multi-glob", help="glob for several seed density dirs (overrides --eval-dir)")
    ap.add_argument("--delta", type=float, default=0.16)
    ap.add_argument("--output", required=True)
    ap.add_argument("--success-radius", type=float, default=0.6)
    ap.add_argument("--collision-thresh", type=float, default=0.65)
    ap.add_argument("--local-radius", type=float, default=1.5)
    ap.add_argument("--approach-steps", type=int, default=20)
    ap.add_argument("--pad-thresh", type=float, default=-999.0)
    args = ap.parse_args()

    tag = f"{args.delta:g}".replace(".", "_")
    if args.multi_glob:
        seed_dirs = sorted(glob.glob(args.multi_glob))
    else:
        seed_dirs = [args.eval_dir]
    allc = {"fwd": [], "locdens": [], "clear": []}
    alls = {"fwd": [], "locdens": [], "clear": []}
    for sd in seed_dirs:
        ddir = os.path.join(sd, f"intensity_{tag}")
        if not os.path.isdir(ddir):
            print(f"[skip] no {ddir}"); continue
        c, s, cnt = analyze_density_dir(ddir, args.success_radius, args.collision_thresh,
                                        args.local_radius, args.approach_steps, args.pad_thresh)
        for k in allc:
            allc[k] += c[k]; alls[k] += s[k]
        print(f"{sd}: success={cnt[0]} collision={cnt[1]} other={cnt[2]} | "
              f"coll_fwd={np.mean(c['fwd']) if c['fwd'] else float('nan'):.3f} "
              f"succ_fwd={np.mean(s['fwd']) if s['fwd'] else float('nan'):.3f}")

    def summ(x):
        a = np.array(x, dtype=float)
        return {"n": int(len(a)), "mean": float(a.mean()) if len(a) else float("nan"),
                "median": float(np.median(a)) if len(a) else float("nan"),
                "std": float(a.std()) if len(a) else float("nan")}
    cf, sf = summ(allc["fwd"]), summ(alls["fwd"])
    cd, sd_ = summ(allc["locdens"]), summ(alls["locdens"])
    speed_gap = cf["mean"] - sf["mean"]
    dens_gap = cd["mean"] - sd_["mean"]
    verdict = ("SPEED/BRAKE lever (A): collisions approach faster than successful gap-threads"
               if speed_gap > 0.15 else
               "PERCEPTION/gap-selection lever (B): collisions in denser pockets, not faster"
               if dens_gap > 0.8 and speed_gap <= 0.15 else "mixed/inconclusive")
    out = {"delta": args.delta, "collision": {"fwd": cf, "locdens": cd, "clear": summ(allc["clear"])},
           "success": {"fwd": sf, "locdens": sd_, "clear": summ(alls["clear"])},
           "speed_gap": speed_gap, "local_density_gap": dens_gap, "verdict": verdict}
    print(f"\ndelta={args.delta}: COLLISION approach fwd {cf}  |  SUCCESS gap fwd {sf}")
    print(f"local-density  COLLISION {cd}  |  SUCCESS {sd_}")
    print(f"approach-speed gap (coll-succ) = {speed_gap:+.3f}   local-density gap = {dens_gap:+.3f}")
    print(f"VERDICT: {verdict}")
    json.dump(out, open(args.output, "w"), indent=2)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
