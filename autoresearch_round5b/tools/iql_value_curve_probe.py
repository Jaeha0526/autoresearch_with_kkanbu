#!/usr/bin/env python3
"""iql_value_curve_probe.py — value-side mechanism probe for IQL/AWR offline-RL runs.

WHY: when an offline-RL composite moves, the explanation usually lives in the value
function, not the success number. This tool extracts and compares, across seeds and
across two arms, the IQL/AWR training curves and flags a common metric artifact.

It reports per-seed trajectories of:
  q_mean, v_mean        — value level (inflation under a higher expectile)
  advantage_mean        — Q - V (mean of UNCLIPPED advantage)
  val_q_loss            — critic TD fit (does it ever find a minimum, or climb?)
  weights_mean          — AWR weight mean

ARTIFACT WARNING it raises automatically: in this codebase the IQL trainer uses
`awr_normalize_weights=True` (src/navigation/training/offline_rl/trainers/
iql_trainer.py), i.e. `weights = weights / mean(weights)`, so the logged
`weights_mean` is pinned to 1.0 BY CONSTRUCTION and is MUTE about weight spread —
do NOT read a flat weights_mean as "advantage degeneration"; the discriminating
quantity (per-transition weight variance / positive-advantage fraction P(Q>V)) is
NOT logged and would need re-instrumented training. The tool prints this caution
whenever weights_mean is ~constant.

SCHEMA DEPENDENCY: reads `<train_glob>.format(seed=)` -> a run dir containing
`training_progress.json` with parallel lists keyed by: step, q_mean, v_mean,
advantage_mean, val_q_loss, weights_mean (extra keys ignored). This is the
offline_rl IQL trainer's progress schema.

USAGE:
  python iql_value_curve_probe.py \
    --arm-a-name exp0.70 --arm-a-train '/.../training_k0_f21_s{seed}/iql_*' --arm-a-seeds 1,42,7 \
    --arm-b-name exp0.85 --arm-b-train '/.../offline_rl/B1/training/seed_{seed}/iql_*' --arm-b-seeds 1,2,3 \
    --steps 50000,100000,150000 \
    --output value_probe.json [--plot value_probe.png]

OUTPUT: prints per-seed value tables + the weights_mean artifact verdict; writes a
JSON summary to --output; optionally saves a 2-panel (weights_mean, val_q_loss) plot.
"""
import argparse, glob, json, os
import numpy as np

CURVES = ("q_mean", "v_mean", "advantage_mean", "val_q_loss", "weights_mean")


def _load_progress(train_glob, seed):
    cands = glob.glob(train_glob.format(seed=seed))
    if not cands:
        return None
    p = os.path.join(sorted(cands)[0], "training_progress.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _at(j, key, step):
    steps = j.get("step", [])
    return j[key][steps.index(step)] if (step in steps and key in j) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for tag in ("a", "b"):
        ap.add_argument(f"--arm-{tag}-name", required=True)
        ap.add_argument(f"--arm-{tag}-train", required=True, help="run-dir glob template with {seed}")
        ap.add_argument(f"--arm-{tag}-seeds", required=True, help="comma-separated seeds")
    ap.add_argument("--steps", default="50000,100000,150000", help="steps to tabulate")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None, help="optional path to save a 2-panel PNG")
    args = ap.parse_args()

    report_steps = [int(x) for x in args.steps.split(",")]
    arms = []
    for tag in ("a", "b"):
        seeds = [int(x) for x in getattr(args, f"arm_{tag}_seeds").split(",")]
        arms.append((getattr(args, f"arm_{tag}_name"), getattr(args, f"arm_{tag}_train"), seeds))

    summary = {"arms": {}, "report_steps": report_steps}
    weights_flat = True
    for name, train_glob, seeds in arms:
        print("=" * 88)
        print(f"### {name} — value curves ###")
        print("=" * 88)
        print(f"{'seed':>6} | " + " | ".join(f"{c}@{st//1000}k"
              for c in ("q_mean", "v_mean", "val_q_loss") for st in report_steps))
        arm_sum = {}
        for s in seeds:
            j = _load_progress(train_glob, s)
            if j is None:
                print(f"{s:>6} | (no training_progress.json)")
                continue
            row = {c: {st: _at(j, c, st) for st in report_steps} for c in CURVES}
            arm_sum[s] = row
            # weights flatness check over the whole logged trajectory (post step 0)
            w = np.array(j.get("weights_mean", [])[1:]) if j.get("weights_mean") else np.array([])
            if w.size and w.std() > 1e-6:
                weights_flat = False
            def fmt(c):
                return " ".join(f"{(row[c][st] if row[c][st] is not None else float('nan')):>8.1f}" for st in report_steps)
            print(f"{s:>6} | {fmt('q_mean')} | {fmt('v_mean')} | {fmt('val_q_loss')}")
        summary["arms"][name] = arm_sum

    print("\n" + "-" * 88)
    if weights_flat:
        print("WEIGHTS_MEAN ARTIFACT: weights_mean is ~constant across all seeds -> almost")
        print("certainly awr_normalize_weights=True (weights/mean(weights)). It is MUTE about")
        print("advantage discrimination. Do NOT infer advantage degeneration from it; the real")
        print("discriminator (weight variance / P(Q>V)) is not logged.")
    else:
        print("weights_mean varies across the trajectory in at least one arm -> potentially")
        print("informative; inspect the spread directly.")

    # quick value-inflation read
    print("\nVALUE-INFLATION READ (q_mean at last report step, seed-mean per arm):")
    last = report_steps[-1]
    for name, _, _ in arms:
        qs = [summary["arms"][name][s]["q_mean"][last] for s in summary["arms"][name]
              if summary["arms"][name][s]["q_mean"][last] is not None]
        if qs:
            print(f"  {name}: mean q@{last//1000}k = {np.mean(qs):.1f} (per-seed {[round(q,1) for q in qs]})")

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nwrote summary -> {args.output}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 6), dpi=100)
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
        for ai, (name, train_glob, seeds) in enumerate(arms):
            for s in seeds:
                j = _load_progress(train_glob, s)
                if j is None:
                    continue
                st = np.array(j["step"]) / 1000.0
                ls = "-" if ai == 0 else "--"
                axes[0].plot(st, j.get("weights_mean", []), ls, color=colors[ai % 4], lw=1.2,
                             label=f"{name}_s{s}")
                axes[1].plot(st, j.get("val_q_loss", []), ls, color=colors[ai % 4], lw=1.2)
        axes[0].set_title("AWR weights_mean (1.0=normalized/mute)"); axes[0].axhline(1.0, color="gray", ls=":", lw=0.8)
        axes[0].set_xlabel("step (k)"); axes[0].legend(fontsize=6); axes[0].set_ylim(0, 2)
        axes[1].set_title("val_q_loss (critic TD fit)"); axes[1].set_xlabel("step (k)")
        plt.tight_layout(); plt.savefig(args.plot)
        print(f"wrote plot -> {args.plot}")


if __name__ == "__main__":
    main()
