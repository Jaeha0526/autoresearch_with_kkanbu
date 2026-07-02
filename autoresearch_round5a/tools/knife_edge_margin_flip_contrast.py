"""knife_edge_margin_flip_contrast.py

Seed-variance-vs-mechanism denoiser for a two-arm density-sweep A/B whose eval
scenarios are BYTE-IDENTICAL across seeds AND across arms (fixed eval scenario
seed — the standard V5 main.py-evaluate setup). Answers the recurring question:
is a per-seed success-variance ASYMMETRY between two arms a real arm-induced
mechanism difference, or just 3-seed sampling noise over a shared knife-edge
regime of marginal near-collision episodes?

For each arm at the chosen density it computes, per shared episode (paired by
index):
  - the tightest SUCCESSFUL-thread clearance = min over the active trajectory of
    (center-distance to nearest obstacle - robot_r - obstacle_r), taken over the
    seeds where that episode SUCCEEDED. This is a NON-CIRCULAR scenario-tightness
    measure (a collided run trivially has clearance ~0, so we read tightness off
    the runs that cleared);
  - the outcome class across seeds: always-success / outcome-FLIP (clip-vs-clear
    depends on seed) / never-success.

It then reports the two diagnostics that separate luck from mechanism:
  (1) MEAN-SHIFT / KNIFE-EDGE-MASS check: do the two arms have the same margin
      distribution (mean, median, fraction in the knife-edge band (0, --knife])?
      Same distribution + same flip count => the arms behave identically; any
      variance asymmetry is sampling noise over a shared set, NOT a mechanism.
      A shifted mean => a genuine behavior change.
  (2) FLIP-vs-MARGIN + shared-set check: are the outcome-flip episodes the
      LOW-margin ones (flip-episode margin << stable-success margin), and is the
      flip set SHARED across arms (Jaccard)? Flips concentrated low + shared =>
      a structural knife-edge regime both arms inherit from the scenario set.

INPUT (per arm): an eval root laid out as
  <arm-eval>/seed_<S>/density/intensity_<DEN>/{trajectories,obstacle_positions,steps_to_goal}.npy
  (the standard V5 evaluator bundle). Scenarios must be shared across seeds & arms
  (the tool VERIFIES obstacle/goal identity and warns if violated).

OUTPUT (JSON): per-arm {always,flip,never} counts, margin mean/median/knife-mass,
flip-vs-stable margin separation, fraction of flips below the knife band, and the
cross-arm flip-set overlap (intersection, union, Jaccard, shared indices).

CPU-only, pure numpy. Promoted from d07-B2 reanalysis_turn_3.py (kkanbu-directed
register turn).
"""
from __future__ import annotations

import argparse
import json
import os
import numpy as np


def _episode_margins(eval_dir: str, robot_r: float, obst_r: float, ep_len: int):
    """Per-episode (success_bool, min-surface-clearance) for one seed/density dir."""
    traj = np.load(os.path.join(eval_dir, "trajectories.npy"))            # (E,T+1,2)
    obs = np.load(os.path.join(eval_dir, "obstacle_positions.npy"))       # (E,N,2)
    steps = np.load(os.path.join(eval_dir, "steps_to_goal.npy"))          # (E,)
    E = traj.shape[0]
    succ = steps < ep_len
    margin = np.full(E, np.nan)
    for e in range(E):
        op = obs[e]
        fin = np.isfinite(op).all(1) & (np.abs(op) < 1e3).all(1)
        op = op[fin]
        disp = np.linalg.norm(np.diff(traj[e], axis=0), axis=1)
        mv = np.where(disp > 1e-3)[0]
        last = int(mv[-1]) + 1 if mv.size else 1
        if op.shape[0] == 0:
            margin[e] = 10.0
            continue
        pos = traj[e, :last]
        dmin = np.linalg.norm(pos[:, None, :] - op[None, :, :], axis=2).min()
        margin[e] = dmin - robot_r - obst_r
    return succ, margin, obs, np.load(os.path.join(eval_dir, "goal_positions.npy"))


def analyze_arm(arm_eval, seeds, den, robot_r, obst_r, knife, ep_len):
    S_list, M_list, ref_obs, ref_goal = [], [], None, None
    for s in seeds:
        ed = os.path.join(arm_eval, f"seed_{s}", "density", f"intensity_{den}")
        succ, margin, obs, goal = _episode_margins(ed, robot_r, obst_r, ep_len)
        S_list.append(succ); M_list.append(margin)
        if ref_obs is None:
            ref_obs, ref_goal = obs, goal
        else:
            if not (np.allclose(np.nan_to_num(ref_obs), np.nan_to_num(obs), atol=1e-3)
                    and np.allclose(ref_goal, goal, atol=1e-3)):
                print(f"  WARNING: scenarios differ across seeds in {arm_eval} "
                      f"(seed {s}) — pairing assumption violated.")
    S = np.stack(S_list)      # (n_seed, E)
    M = np.stack(M_list)
    E = S.shape[1]
    nsucc = S.sum(0)
    flip = (nsucc > 0) & (nsucc < S.shape[0])
    always = nsucc == S.shape[0]
    never = nsucc == 0
    tight = np.array([M[:, e][S[:, e]].min() if S[:, e].any() else np.nan
                      for e in range(E)])
    has = np.isfinite(tight)
    flm = tight[flip & has]
    stm = tight[always]
    res = dict(
        n_episodes=int(E), n_seeds=int(S.shape[0]),
        always_success=int(always.sum()), flip=int(flip.sum()), never_success=int(never.sum()),
        thread_margin_mean=float(np.nanmean(tight)), thread_margin_median=float(np.nanmedian(tight)),
        knife_edge_mass=float(np.mean((tight[has] > 0) & (tight[has] <= knife))),
        flip_margin_mean=float(np.nanmean(flm)) if flm.size else None,
        flip_margin_median=float(np.nanmedian(flm)) if flm.size else None,
        stable_margin_mean=float(np.nanmean(stm)) if stm.size else None,
        stable_margin_median=float(np.nanmedian(stm)) if stm.size else None,
        frac_flips_below_knife=float(np.mean(flm <= knife)) if flm.size else None,
        margin_p10=float(np.percentile(tight[has], 10)) if has.any() else None,
        flip_indices=sorted(np.where(flip)[0].tolist()),
        ref_obs=ref_obs, ref_goal=ref_goal,
    )
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a-eval", required=True, help="arm-A eval root (contains seed_<S>/density/...)")
    ap.add_argument("--arm-b-eval", required=True, help="arm-B eval root")
    ap.add_argument("--arm-a-name", default="A")
    ap.add_argument("--arm-b-name", default="B")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--density", default="0_16", help="intensity_<DEN> suffix, e.g. 0_16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--knife", type=float, default=0.30, help="knife-edge band upper edge (m)")
    ap.add_argument("--episode-length", type=int, default=3000)
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    arms = {args.arm_a_name: args.arm_a_eval, args.arm_b_name: args.arm_b_eval}
    out = {}
    for name, ev in arms.items():
        print(f"\n[{name}]  {ev}")
        r = analyze_arm(ev, seeds, args.density, args.robot_radius,
                        args.obstacle_radius, args.knife, args.episode_length)
        print(f"  always-success={r['always_success']} flip={r['flip']} never={r['never_success']}")
        print(f"  thread-margin mean={r['thread_margin_mean']:.3f} median={r['thread_margin_median']:.3f}"
              f"  knife-edge-mass(0,{args.knife}]={r['knife_edge_mass']:.3f}")
        print(f"  flip-margin mean={r['flip_margin_mean']} median={r['flip_margin_median']}"
              f"  stable-margin mean={r['stable_margin_mean']} median={r['stable_margin_median']}")
        print(f"  frac flips below knife={r['frac_flips_below_knife']}")
        out[name] = r

    # cross-arm scenario-identity check + flip-set overlap
    names = list(arms)
    a, b = out[names[0]], out[names[1]]
    same_scn = (np.allclose(np.nan_to_num(a.pop("ref_obs")), np.nan_to_num(b.pop("ref_obs")), atol=1e-3)
                and np.allclose(a.pop("ref_goal"), b.pop("ref_goal"), atol=1e-3))
    sa, sb = set(a["flip_indices"]), set(b["flip_indices"])
    inter, union = sa & sb, sa | sb
    overlap = dict(scenarios_identical_across_arms=bool(same_scn),
                   inter=len(inter), union=len(union),
                   jaccard=len(inter) / max(len(union), 1),
                   shared_indices=sorted(inter))
    print(f"\n--- cross-arm flip-set overlap ---")
    print(f"  scenarios identical across arms: {same_scn}")
    print(f"  |inter|={len(inter)} |union|={len(union)} Jaccard={overlap['jaccard']:.2f}")
    out["_cross_arm"] = overlap

    json.dump(out, open(args.output, "w"), indent=2, default=float)
    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
