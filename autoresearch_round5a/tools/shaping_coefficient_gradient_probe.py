#!/usr/bin/env python3
"""shaping_coefficient_gradient_probe.py

IS A SWEPT REWARD-SHAPING TERM LOAD-BEARING, OR DECORATIVE-AT-THE-COMPOSITE-OPTIMUM?

A single-coefficient shaping term (e.g. an inverse-TTC / closing-speed braking penalty,
a clearance bonus, a smoothness penalty) is supposed to induce a behavioral GRADIENT.
This probe answers the falsifier that recurs across any "add one swept shaping coefficient"
experiment: does the term actually move behavior as its strength rises, or does the
composite-optimal coefficient just sit at the strength whose behavioral footprint is ~zero
(so the composite "win" came from the rest of the recipe, not the term)?

WHAT IT MEASURES, across a set of coefficient arms (each a density-sweep eval bundle):
  1. MECHANISTIC GRADIENT — the behavioral curve the term is meant to bend. By default the
     braking curve: commanded planar speed binned by surface clearance to the nearest obstacle
     at the tail density. The reported `slope` = mean(near bin) - mean(far bin); a term that
     induces braking makes this NEGATIVE and DEEPENING as the coefficient rises. A ~flat slope
     at every strength == decorative (no gradient at any strength).
  2. TRADE-OFF LEDGER — from each arm's metrics.json: success/collision/fall at a TAIL density
     (where the term is meant to help) vs MID-BAND densities (which it must not damage). Shows
     whether a bigger coefficient buys tail improvement or just over-applies the term and craters
     winnable mid-band layouts (the classic "priced out at the composite optimum" signature).

VERDICT (heuristic, printed + in JSON):
  - LOAD_BEARING        : slope deepens monotonically with coefficient AND tail success improves
                          without mid-band regression.
  - DECORATIVE_AT_OPTIMUM: slope ~flat across all strengths (no mechanistic gradient) — the
                          composite-best arm's footprint is ~zero; term is not load-bearing.
  - OVER-APPLIED_TRADE  : slope does deepen but tail gain < mid-band loss as coefficient rises
                          (the term works mechanically but is net-negative — composite prices it out).

This is the COEFFICIENT-SWEEP complement to braking_curve_and_speed_floor_probe.py (single-arm
curve) and deployed_speed_by_inverse_ttc_gate_firing.py (gate-fire frequency). It deliberately
does NOT re-implement those — it asks the cross-arm "load-bearing vs decorative" question they
can't answer alone. The mechanistic-curve channel is pluggable via --channel (currently
'braking' = commanded speed vs clearance; the trade-off ledger is channel-agnostic).

APPLICABLE WHEN
  Any experiment that adds ONE swept reward-shaping coefficient and reports a composite move,
  and you must decide whether the term is responsible for the move or merely decorative at the
  winning coefficient. Promoted from d06-B2 (inverse-TTC braking penalty, found DECORATIVE_AT_OPTIMUM).

USAGE
  python autoresearch_round5a/tools/shaping_coefficient_gradient_probe.py \
    --eval-dirs '<arm_c2>/density,<arm_c5>/density,<arm_c10>/density' \
    --labels '2.0,5.0,10.0' \
    --tail-density 0_16 --midband-densities 0_04,0_08 \
    --output gradient.json [--seeds 1] [--channel braking] [--plot grad.png]
  Each --eval-dirs entry is a dir containing intensity_<d>/ subdirs (each with trajectories.npy,
  commands.npy, obstacle_positions.npy, steps_to_goal.npy, metrics.json). If an entry is a
  template containing the literal '{s}', --seeds expands it (multi-seed pooling).
"""
import argparse, json, os
import numpy as np

CTRL_DT_DEFAULT = 0.02


def real_obstacles(o, sentinel=100.0):
    return o[np.abs(o[:, 0]) < sentinel]


def smooth(x, w=5):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="same")


def load_density(path):
    return (np.load(path + "/commands.npy"),
            np.load(path + "/trajectories.npy"),
            np.load(path + "/obstacle_positions.npy"),
            np.load(path + "/steps_to_goal.npy"))


def braking_curve(arm_paths, tail_d, bins, robot_r, obs_r, ctrl_dt):
    """Commanded planar speed binned by SURFACE clearance to nearest obstacle, at tail density.
    Returns per-bin mean speed (len = len(bins)-1) and slope (near minus far over populated bins).
    Excludes post-terminal stationary steps by truncating to steps_to_goal for successes."""
    surf = robot_r + obs_r
    binsum = np.zeros(len(bins) - 1)
    bincnt = np.zeros(len(bins) - 1)
    for p in arm_paths:
        dpath = p + f"/intensity_{tail_d}"
        if not os.path.isdir(dpath):
            continue
        cmd, traj, obs, s2g = load_density(dpath)
        N, T = cmd.shape[0], cmd.shape[1]
        for i in range(N):
            ro = real_obstacles(obs[i])
            if ro.shape[0] == 0:
                continue
            success = s2g[i] < T
            end = min(int(s2g[i]) if success else T, T)
            pos = traj[i, :end]
            if pos.shape[0] < 1:
                continue
            d = np.linalg.norm(pos[:, None, :] - ro[None, :, :], axis=2).min(axis=1)
            clear = d - surf  # surface clearance
            cspd = np.linalg.norm(cmd[i, :end, :2], axis=1)
            bi = np.digitize(clear, bins) - 1
            for b in range(len(bins) - 1):
                m = bi == b
                if m.any():
                    binsum[b] += cspd[m].sum()
                    bincnt[b] += m.sum()
    curve = np.where(bincnt > 0, binsum / np.maximum(bincnt, 1), np.nan)
    pop = np.where(bincnt > 0)[0]
    slope = float(curve[pop[0]] - curve[pop[-1]]) if len(pop) >= 2 else float("nan")
    return curve.tolist(), bincnt.tolist(), slope


def outcome_row(arm_paths, dens):
    """Mean success/coll/fall across the (seed) arm_paths for one density, from metrics.json."""
    s = c = f = 0.0
    n = 0
    for p in arm_paths:
        mp = p + f"/intensity_{dens}/metrics.json"
        if not os.path.isfile(mp):
            continue
        m = json.load(open(mp))["metrics"]
        s += m["success_rate"]; c += m.get("collision_rate", float("nan"))
        f += m.get("fall_rate", float("nan")); n += 1
    if n == 0:
        return None
    return dict(success=100 * s / n, collision=100 * c / n, fall=100 * f / n, n=n)


def expand(entry, seeds):
    if "{s}" in entry:
        return [entry.format(s=s) for s in seeds]
    return [entry]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", required=True, help="comma list of arm dirs (each holding intensity_<d>/); may contain {s} for --seeds expansion")
    ap.add_argument("--labels", required=True, help="comma list of coefficient labels, one per arm (ascending strength)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--tail-density", default="0_16")
    ap.add_argument("--midband-densities", default="0_04,0_08")
    ap.add_argument("--seeds", default="1", help="comma list, used only if an --eval-dirs entry contains {s}")
    ap.add_argument("--channel", default="braking", choices=["braking"], help="mechanistic curve channel")
    ap.add_argument("--clearance-bins", default="0.0,0.5,1.0,1.7,2.7,99", help="surface-clearance bin edges (m)")
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--ctrl-dt", type=float, default=CTRL_DT_DEFAULT)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    arms = args.eval_dirs.split(",")
    labels = args.labels.split(",")
    assert len(arms) == len(labels), "eval-dirs and labels length mismatch"
    seeds = [int(x) for x in args.seeds.split(",")]
    bins = [float(x) for x in args.clearance_bins.split(",")]
    mid = args.midband_densities.split(",")

    result = {"channel": args.channel, "tail_density": args.tail_density,
              "midband_densities": mid, "clearance_bins": bins, "arms": []}
    slopes = []
    print(f"=== shaping_coefficient_gradient_probe ({args.channel}) ===")
    print(f"clearance bins (m): {bins}")
    for entry, lab in zip(arms, labels):
        paths = expand(entry, seeds)
        curve, cnt, slope = braking_curve(paths, args.tail_density, bins, args.robot_radius, args.obstacle_radius, args.ctrl_dt)
        tail = outcome_row(paths, args.tail_density)
        mids = {d: outcome_row(paths, d) for d in mid}
        slopes.append(slope)
        result["arms"].append(dict(label=lab, paths=paths, curve=curve, counts=cnt, slope=slope,
                                   tail=tail, midband=mids))
        cs = " ".join(f"{v:5.2f}" if not np.isnan(v) else "  nan" for v in curve)
        print(f"\ncoeff {lab:>5} | tail-d{args.tail_density} speed-by-clearance: {cs}  slope(near-far)={slope:+.3f}")
        if tail:
            print(f"            tail s/c/f = {tail['success']:.0f}/{tail['collision']:.0f}/{tail['fall']:.0f}")
        for d, mo in mids.items():
            if mo:
                print(f"            mid d{d} s/c/f = {mo['success']:.0f}/{mo['collision']:.0f}/{mo['fall']:.0f}")

    # ---- verdict ----
    valid = [s for s in slopes if not np.isnan(s)]
    flat = all(abs(s) < 0.15 for s in valid) if valid else True
    deepening = (len(valid) >= 2 and all(valid[i] <= valid[i + 1] + 1e-6 for i in range(len(valid) - 1))
                 and valid[-1] - valid[0] > 0.1)
    # tail vs mid trade as coefficient rises (first vs last arm)
    def succ(o, d):
        r = o.get(d) if isinstance(o, dict) else None
        return r["success"] if r else float("nan")
    a0, a1 = result["arms"][0], result["arms"][-1]
    tail_gain = (a1["tail"]["success"] - a0["tail"]["success"]) if (a0["tail"] and a1["tail"]) else float("nan")
    mid_loss = np.nanmean([succ(a0["midband"], d) - succ(a1["midband"], d) for d in mid])
    if flat:
        verdict = "DECORATIVE_AT_OPTIMUM"
    elif deepening and (np.isnan(tail_gain) or tail_gain >= 0) and (np.isnan(mid_loss) or mid_loss <= 1.0):
        verdict = "LOAD_BEARING"
    else:
        verdict = "OVER-APPLIED_TRADE"
    result["verdict"] = verdict
    result["slope_trend"] = slopes
    result["tail_success_gain_strong_minus_weak"] = tail_gain
    result["midband_success_loss_strong_minus_weak"] = float(mid_loss)
    print(f"\nslopes across coefficients (weak->strong): {[round(s,3) for s in slopes]}")
    print(f"tail success gain (strong-weak): {tail_gain:+.1f} pp | mid-band success loss (strong-weak): {mid_loss:+.1f} pp")
    print(f"VERDICT: {verdict}")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            ctr = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
            fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
            for arm in result["arms"]:
                ax.plot(ctr, arm["curve"], marker="o", label=f"coeff {arm['label']} (slope {arm['slope']:+.2f})")
            ax.set_xlabel("surface clearance to nearest obstacle (m)")
            ax.set_ylabel(f"commanded planar speed (tail d{args.tail_density})")
            ax.set_title(f"shaping-coefficient gradient probe — verdict {verdict}")
            ax.legend(); ax.grid(alpha=0.3)
            fig.savefig(args.plot, bbox_inches="tight")
            print(f"plot -> {args.plot}")
        except Exception as e:
            print(f"plot skipped: {e}")

    json.dump(result, open(args.output, "w"), indent=2)
    print(f"json -> {args.output}")


if __name__ == "__main__":
    main()
