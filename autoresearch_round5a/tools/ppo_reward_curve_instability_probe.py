#!/usr/bin/env python3
"""PPO training-reward instability / dose-response probe.

Parses one or more PPO training SLURM .out logs (the `Step: N | Reward: R ± S`
progress lines this repo's navigation trainer prints) and computes the
training-STABILITY signature that discriminates:

  * a CONVERGED-then-DEGRADED policy from a stably-improving one
    (reward early-third vs late-third trend);
  * a GENUINE optimization instability from a shaped-reward BOOKKEEPING artifact
    (late/early reward-STD ratio: a bookkeeping mean-shift leaves variance flat,
     a real instability inflates it);
  * an UNDERTRAINED eval checkpoint from an honest best-by-objective one
    (peak-reward step as a fraction of the run: a peak at the run START = the
     eval ckpt may be undertrained; a peak deep into the run = honest 'best
     achievable');
  * a DOSE-RESPONSE across a swept hyperparameter (run the probe over the sweep
    arms and read whether the std-blowup is monotone in the knob).

Motivation: after checkpoint-selection confounds (R5 d11) and reward-reshaping
instabilities (R5 d10-B3, where a too-strong inverse-TTC penalty destabilized
PPO with a reproducible ~1.6x reward-std blowup across seeds), this is a reflexive
check for ANY reward-shaping or hyperparameter-stability question: is the eval
checkpoint honest, is the 'failure' a real optimization failure or an artifact?

INPUT  : one or more training .out log files (or globs).
OUTPUT : JSON with per-log {peak_reward, peak_step, peak_frac_of_run, final,
         early/late reward mean, reward trend, early/late std, std_ratio} and a
         cross-log dose-response summary (std_ratio ordered by parsed label).

Usage:
  python autoresearch_round5a/tools/ppo_reward_curve_instability_probe.py \
      --logs '<dir>/d10-B3_train_s*_k1.0_*.out' '<dir>/d10-B3_train_s1_k0.5_*.out' \
      --output instability.json
  # --eval-dir is accepted as an alias for a directory to glob *.out from.
"""
import argparse, glob, json, os, re
import numpy as np

PROG = re.compile(r"Step:\s*([\d,]+)\s*\|\s*Reward:\s*(-?[\d.]+)\s*±\s*([\d.]+)")


def parse_log(path):
    steps, rew, std = [], [], []
    with open(path) as f:
        for line in f:
            m = PROG.search(line)
            if m:
                steps.append(int(m.group(1).replace(",", "")))
                rew.append(float(m.group(2)))
                std.append(float(m.group(3)))
    return np.array(steps), np.array(rew), np.array(std)


def describe(path):
    s, r, sd = parse_log(path)
    if len(s) == 0:
        return {"log": os.path.basename(path), "error": "no Step|Reward lines parsed"}
    n = len(r)
    third = max(1, n // 3)
    pk = int(r.argmax())
    early_r, late_r = float(r[:third].mean()), float(r[-third:].mean())
    early_sd, late_sd = float(sd[:third].mean()), float(sd[-third:].mean())
    total = int(s[-1])
    return {
        "log": os.path.basename(path),
        "n_points": n,
        "total_steps": total,
        "peak_reward": float(r[pk]),
        "peak_step": int(s[pk]),
        "peak_frac_of_run": round(s[pk] / total, 3) if total else None,
        "final_reward": float(r[-1]),
        "final_std": float(sd[-1]),
        "reward_early3rd": round(early_r, 2),
        "reward_late3rd": round(late_r, 2),
        "reward_trend": round(late_r - early_r, 2),
        "std_early3rd": round(early_sd, 2),
        "std_late3rd": round(late_sd, 2),
        "std_ratio_late_over_early": round(late_sd / early_sd, 3) if early_sd else None,
        # heuristic flags
        "flag_variance_blowup": (late_sd / early_sd) > 1.25 if early_sd else None,
        "flag_reward_degraded": (late_r - early_r) < -0.05 * abs(early_r) if early_r else None,
        "flag_peak_undertrained_risk": (s[pk] / total) < 0.10 if total else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", default=None,
                    help="one or more training .out files or globs")
    ap.add_argument("--eval-dir", default=None,
                    help="alias: a directory to glob '*train*.out' from (for CLI uniformity)")
    ap.add_argument("--output", required=True, help="output JSON path")
    args = ap.parse_args()

    paths = []
    if args.logs:
        for pat in args.logs:
            paths.extend(sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else []))
    if args.eval_dir:
        paths.extend(sorted(glob.glob(os.path.join(args.eval_dir, "*train*.out"))))
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("no log files matched --logs / --eval-dir")

    per_log = [describe(p) for p in paths]
    # dose-response summary: std_ratio per log (caller orders by their swept knob)
    dose = {d["log"]: d.get("std_ratio_late_over_early") for d in per_log if "error" not in d}
    out = {
        "n_logs": len(per_log),
        "per_log": per_log,
        "std_ratio_by_log": dose,
        "interpretation": (
            "std_ratio>1.25 with reward_trend<0 = genuine optimization instability "
            "(variance inflation, not a mean-shift bookkeeping artifact). A monotone "
            "std_ratio across a swept knob = dose-dependent instability caused by the knob "
            "magnitude. peak_frac_of_run<0.10 = the eval reward-max ckpt may be undertrained; "
            "peak deep into the run = honest best-achievable policy."
        ),
    }
    def _np(o):
        if hasattr(o, "item"):
            return o.item()
        raise TypeError(repr(o))
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2, default=_np)
    print(json.dumps(out, indent=2, default=_np))


if __name__ == "__main__":
    main()
