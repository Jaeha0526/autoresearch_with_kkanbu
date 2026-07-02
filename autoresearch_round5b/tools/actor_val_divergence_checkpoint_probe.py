#!/usr/bin/env python3
"""actor_val_divergence_checkpoint_probe.py

Offline-RL (IQL/AWR) training-quality + checkpoint-selection confound probe.

PURPOSE
  Detect (a) whether the actor's validation loss CONVERGES or DIVERGES over training,
  and (b) whether different seeds/arms were EVALUATED at different points on the
  training trajectory (the checkpoint-selection artifact that inflates seed-to-seed
  variance). Built for offline_rl-B1, where seed_1 was eval'd at its transient step-10k
  'best' (val 15.8) while its step_150000 checkpoint was +235% worse, and seeds 2,3
  never beat init (best_step=0) — so the composite spread was largely a checkpoint
  artifact stacked on a genuine actor-divergence training failure.

INPUT  (per seed, the IQL run dir produced by the offline_rl trainer)
  <run>/training_progress.json   curves incl. 'step' + 'val_loss_smooth' (and q_mean/
                                 v_mean/advantage_mean/val_q_loss/weights_mean if present)
  <run>/training_summary.json    training_results.{best_step,best_val_loss_smooth,
                                 actual_steps_trained}

OUTPUT
  Printed table + JSON: per seed the init/min/final val_loss_smooth, best_step, whether
  val ever beat init, and val_loss at each --steps query point (so you can read off how
  degraded the eval-loaded checkpoint was vs the 'best'). Flags DIVERGED seeds and a
  MATCHED-STEP warning if the seeds' best_steps differ.

USAGE
  python actor_val_divergence_checkpoint_probe.py \
      --train-glob '/.../offline_rl/B1/training/seed_{seed}/iql_*' \
      --seeds 1,2,3 --steps 10000,150000,200000 --output divergence.json

APPLICABLE WHEN
  Explaining seed-to-seed variance / a flat composite for any offline_rl (IQL/AWR/CQL)
  experiment whose trainer writes training_progress.json + training_summary.json — BEFORE
  trusting a per-seed composite, confirm the actor trained and that all seeds were read at
  a comparable checkpoint step. Schema: the offline_rl IQL training_progress/summary layout.
  CPU-only.
"""
import argparse, glob, json
import numpy as np


def load_run(train_glob, seed):
    run = sorted(glob.glob(train_glob.replace("{seed}", str(seed))))
    if not run:
        raise FileNotFoundError(f"no run dir for seed {seed}: {train_glob}")
    run = run[-1]
    prog = json.load(open(f"{run}/training_progress.json"))
    summ = json.load(open(f"{run}/training_summary.json"))
    return run, prog, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-glob", required=True,
                    help="glob to the IQL run dir with a {seed} placeholder, e.g. '.../seed_{seed}/iql_*'")
    ap.add_argument("--seeds", default="1,2,3", help="comma list of seeds")
    ap.add_argument("--steps", default="10000,150000,200000",
                    help="comma list of training steps to report val_loss at (checkpoint quality)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    steps = [int(s) for s in args.steps.split(",")]
    out = {"seeds": {}, "steps_queried": steps}
    best_steps = {}

    hdr = f"{'seed':>5} {'init':>8} {'min':>8} {'min@step':>9} {'final':>8} {'best_step':>9} {'beat_init':>9}"
    hdr += "".join(f" {('val@'+str(t//1000)+'k'):>10}" for t in steps)
    print(hdr)
    for s in seeds:
        run, prog, summ = load_run(args.train_glob, s)
        step = np.asarray(prog["step"], float)
        vls = np.asarray(prog["val_loss_smooth"], float)
        tr = summ.get("training_results", {})
        imin = int(np.argmin(vls))
        beat = bool(vls.min() < vls[0])
        best_steps[s] = tr.get("best_step")
        per_step = {}
        for t in steps:
            j = int(np.argmin(np.abs(step - t)))
            per_step[t] = float(vls[j]) if abs(step[j] - t) <= max(6000, 0.1 * t) else None
        diverged = (not beat) or (vls[-1] > 1.5 * vls.min())
        out["seeds"][s] = {
            "run": run, "init": float(vls[0]), "min": float(vls.min()),
            "min_at_step": int(step[imin]), "final": float(vls[-1]),
            "best_step": tr.get("best_step"), "best_val": tr.get("best_val_loss_smooth"),
            "actual_steps": tr.get("actual_steps_trained"),
            "ever_beat_init": beat, "diverged": bool(diverged),
            "val_at_steps": per_step,
            "value_side": {k: float(np.asarray(prog[k])[min(imin, len(prog[k]) - 1)])
                           for k in ("q_mean", "v_mean", "advantage_mean", "val_q_loss", "weights_mean")
                           if k in prog},
        }
        row = f"{s:>5} {vls[0]:>8.2f} {vls.min():>8.2f} {int(step[imin]):>9} {vls[-1]:>8.2f} {str(tr.get('best_step')):>9} {str(beat):>9}"
        row += "".join(f" {('NA' if per_step[t] is None else f'{per_step[t]:.2f}'):>10}" for t in steps)
        print(row + ("   <-- DIVERGED" if diverged else ""))

    out["matched_step"] = (len(set(best_steps.values())) == 1)
    if not out["matched_step"]:
        print(f"\nWARNING: seeds were checkpointed/eval'd at DIFFERENT best_steps {best_steps} "
              f"-> per-seed composites are confounded by checkpoint selection. "
              f"A matched-step re-eval is the clean confound-closer.")
    json.dump(out, open(args.output, "w"), indent=2)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
