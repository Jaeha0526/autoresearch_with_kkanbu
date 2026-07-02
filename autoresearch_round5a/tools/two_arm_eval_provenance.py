#!/usr/bin/env python3
"""two_arm_eval_provenance.py — confound-closer / eval-provenance audit for any
two-arm density-sweep comparison (candidate vs anchor/baseline).

WHY: a "delta vs anchor" is only trustworthy if both arms were evaluated at the
same point on the training trajectory. This tool surfaces, per seed and per arm:
  * which training checkpoint/step the eval ACTUALLY loaded (eval JSON `checkpoint`)
  * training_summary `best_step` / `stopped_early` / `num_steps`
  * which checkpoints exist on disk
  * per-density success + failure-mode breakdown (collision / stuck_timeout /
    timeout_insufficient_progress / early_termination)
  * per-seed WEIGHTED composite (program.md §2; 1/1/1/1.5/2/2.5, denom 9.0 — never
    the plain mean) and a matched-step warning if the arms did not evaluate the same step.
It was built to close the offline_rl-B1 early-stop confound (B0 anchor seeds were
eval'd at a MIX of step_150000 / best=190k / best=490k while the candidate was all
at step_150000; the longest-trained anchor seed was its worst, refuting the
under-training escape hatch).

SCHEMA DEPENDENCY (read this before reuse): this tool reads the offline_rl eval/
training schema —
  eval:     <eval_template>.format(seed=, density=) -> evaluation_results.json with
            keys: checkpoint, metrics.{success_rate,collision_rate,timeout_rate},
            failure_analysis.reasons.{collision,stuck_timeout,
            timeout_insufficient_progress,early_termination}
  training: <train_glob>.format(seed=) -> a run dir holding training_summary.json
            (training_results.{best_step,stopped_early}, training_config.num_steps)
            and checkpoints/.
Success rates are assumed already in PERCENT (offline_rl `evaluation_results.json`
convention). If you point this at a `metrics.json` (fraction) schema, multiply by
100 first or extend `_load_eval`. compute_composite_score.py has a documented
incompatibility with this same offline_rl layout — same hazard class.

USAGE:
  python two_arm_eval_provenance.py \
    --arm-a-name B0_exp0.70 \
    --arm-a-eval  '/.../offline_rl_mixed_quality/results/k0_f21_s{seed}/d_{density}/evaluation_results.json' \
    --arm-a-train '/.../offline_rl_mixed_quality/training_k0_f21_s{seed}/iql_*' \
    --arm-a-seeds 1,42,7 \
    --arm-b-name B1_exp0.85 \
    --arm-b-eval  '/.../offline_rl/B1/eval/seed_{seed}/d_{density}/evaluation_results.json' \
    --arm-b-train '/.../offline_rl/B1/training/seed_{seed}/iql_*' \
    --arm-b-seeds 1,2,3 \
    --densities 0.01,0.02,0.04,0.08,0.12,0.16 \
    --output provenance.json

OUTPUT: prints the provenance + failure-mode tables and a matched-step verdict;
writes a JSON summary to --output.
"""
import argparse, glob, json, os
import numpy as np

REASONS = ("collision", "stuck_timeout", "timeout_insufficient_progress", "early_termination")


def _load_eval(eval_template, seed, density):
    path = eval_template.format(seed=seed, density=density)
    if not os.path.exists(path):
        return None
    j = json.load(open(path))
    m = j.get("metrics", {})
    r = j.get("failure_analysis", {}).get("reasons", {})
    return {
        "checkpoint": j.get("checkpoint", "?"),
        "success": m.get("success_rate"),
        "collision_rate": m.get("collision_rate"),
        "timeout_rate": m.get("timeout_rate"),
        "final_distance_mean": m.get("final_distance_mean"),
        "avg_steps": m.get("avg_steps_to_goal"),
        "reasons": {k: r.get(k, 0) for k in REASONS},
    }


def _load_training(train_glob, seed):
    cands = glob.glob(train_glob.format(seed=seed))
    if not cands:
        return {"run_dir": None}
    d = sorted(cands)[0]
    out = {"run_dir": d, "best_step": None, "stopped_early": None, "num_steps": None,
           "checkpoints": []}
    sp = os.path.join(d, "training_summary.json")
    if os.path.exists(sp):
        j = json.load(open(sp))
        tr = j.get("training_results", {})
        out["best_step"] = tr.get("best_step")
        out["stopped_early"] = tr.get("stopped_early")
        out["num_steps"] = j.get("training_config", {}).get("num_steps")
    ckpt_dir = os.path.join(d, "checkpoints")
    if os.path.isdir(ckpt_dir):
        out["checkpoints"] = sorted(os.path.basename(p) for p in glob.glob(ckpt_dir + "/*")
                                    if os.path.basename(p) == "best"
                                    or os.path.basename(p).startswith("step_"))
    return out


def _eval_step(checkpoint_str):
    """Best-effort: extract the evaluated step label from a checkpoint path."""
    base = os.path.basename(checkpoint_str.rstrip("/"))
    return base  # 'best' or 'step_150000' etc.


# WEIGHTED composite (program.md §2). denom = sum of weights for densities present.
COMPOSITE_WEIGHTS = {"0.01": 1.0, "0.02": 1.0, "0.04": 1.0, "0.08": 1.5, "0.12": 2.0, "0.16": 2.5}


def audit_arm(name, eval_template, train_glob, seeds, densities):
    arm = {"name": name, "seeds": {}}
    for s in seeds:
        # provenance (checkpoint label) read from the first present density
        ev_first = next((_load_eval(eval_template, s, d) for d in densities
                         if _load_eval(eval_template, s, d) is not None), None)
        train = _load_training(train_glob, s)
        per_density = {}
        wnum = 0.0
        wden = 0.0
        for d in densities:
            e = _load_eval(eval_template, s, d)
            if e is None:
                continue
            per_density[d] = e
            w = COMPOSITE_WEIGHTS.get(d, 1.0)
            wnum += w * e["success"]
            wden += w
        arm["seeds"][s] = {
            "eval_checkpoint": ev_first["checkpoint"] if ev_first else None,
            "eval_step_label": _eval_step(ev_first["checkpoint"]) if ev_first else None,
            "training": train,
            "per_density": per_density,
            "composite_weighted": (wnum / wden) if wden else None,
        }
    return arm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for tag in ("a", "b"):
        ap.add_argument(f"--arm-{tag}-name", required=True)
        ap.add_argument(f"--arm-{tag}-eval", required=True,
                        help="eval JSON path template with {seed} and {density}")
        ap.add_argument(f"--arm-{tag}-train", required=True,
                        help="training run-dir glob template with {seed}")
        ap.add_argument(f"--arm-{tag}-seeds", required=True, help="comma-separated seeds")
    ap.add_argument("--densities", default="0.01,0.02,0.04,0.08,0.12,0.16")
    ap.add_argument("--output", required=True, help="path to write JSON summary")
    args = ap.parse_args()

    densities = args.densities.split(",")
    arms = []
    for tag in ("a", "b"):
        seeds = [int(x) for x in getattr(args, f"arm_{tag}_seeds").split(",")]
        arms.append(audit_arm(getattr(args, f"arm_{tag}_name"),
                              getattr(args, f"arm_{tag}_eval"),
                              getattr(args, f"arm_{tag}_train"),
                              seeds, densities))

    # ---- report ----
    print("=" * 84)
    print("EVAL-PROVENANCE AUDIT (which checkpoint/step each seed actually evaluated)")
    print("=" * 84)
    all_eval_labels = set()
    for arm in arms:
        print(f"\n### {arm['name']} ###")
        for s, info in arm["seeds"].items():
            tr = info["training"]
            print(f"  seed {s}: eval@{info['eval_step_label']}  | best_step={tr.get('best_step')} "
                  f"stopped_early={tr.get('stopped_early')} num_steps={tr.get('num_steps')} "
                  f"| composite_weighted={info['composite_weighted']:.2f}" if info['composite_weighted'] is not None
                  else f"  seed {s}: eval@{info['eval_step_label']} (no eval data)")
            all_eval_labels.add(info["eval_step_label"])

    print("\n" + "-" * 84)
    matched = len(all_eval_labels) == 1
    print(f"MATCHED-STEP VERDICT: {'OK — all seeds evaluated the same checkpoint label' if matched else 'CONFOUND — arms/seeds evaluated DIFFERENT checkpoints: ' + str(sorted(all_eval_labels))}")
    if not matched:
        print("  -> A composite delta between the arms may be partly a checkpoint/training-length")
        print("     artifact. Check whether later-checkpoint seeds actually outperform earlier ones")
        print("     (if the longest-trained seed is NOT the best, under-training is refuted).")

    print("\n" + "=" * 84)
    print("PER-DENSITY FAILURE-MODE BREAKDOWN (seed-mean per arm)")
    print("=" * 84)
    summary = {"arms": {}, "matched_step": matched, "eval_labels": sorted(all_eval_labels)}
    for arm in arms:
        print(f"\n### {arm['name']} ###")
        print(f"{'d':>5} | {'succ':>5} | " + " ".join(f"{r[:6]:>7}" for r in REASONS))
        arm_sum = {"per_density": {}, "composite_weighted_mean": None}
        comps = [i["composite_weighted"] for i in arm["seeds"].values() if i["composite_weighted"] is not None]
        arm_sum["composite_weighted_mean"] = float(np.mean(comps)) if comps else None
        for d in densities:
            rows = [i["per_density"].get(d) for i in arm["seeds"].values() if d in i["per_density"]]
            if not rows:
                continue
            succ = float(np.mean([r["success"] for r in rows]))
            rmean = {k: float(np.mean([r["reasons"][k] for r in rows])) for k in REASONS}
            arm_sum["per_density"][d] = {"success": succ, "reasons": rmean}
            print(f"{d:>5} | {succ:>5.1f} | " + " ".join(f"{rmean[r]:>7.1f}" for r in REASONS))
        summary["arms"][arm["name"]] = arm_sum

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote summary -> {args.output}")


if __name__ == "__main__":
    main()
