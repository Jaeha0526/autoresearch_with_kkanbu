"""Resolve 'intrinsic harm vs undertraining' when an arm early-stopped sooner than baseline.

Promoted from d09-B4 mechanism analysis (turn 3). A recurring checkpoint-comparability
confound: arm A (e.g. an augmentation / ablation) early-stops at step S_A while the baseline B
trains to S_B >> S_A. Is A's deficit caused by the intervention, or merely by training for
fewer steps? This tool applies the clean separator:

  (1) PLATEAU: does A's validation loss plateau (its tail ~ its best), i.e. more steps would
      not help? AND does a residual loss-floor GAP between A and B persist at the plateau?
  (2) MATCHED-BUDGET: read the baseline's validation loss AT A's stopping step (from B's
      training_history). If B-at-S_A already BEATS A's best floor, A's harm is NOT undertraining
      — B at the same budget is already better. (Load-bearing single fact.)

Verdict = "intrinsic_to_intervention" IF (A plateaus with a persistent floor gap) AND
(baseline-at-matched-budget beats A's floor); else "undertraining_not_excluded" (state as an
open confound rather than concluding).

Reads brax/BC `training_summary.json` files: training_history{step,val_loss}, training_results
{best_step,best_val_loss,stopped_early}.

INPUT:
  --early-summary     training_summary.json of the early-stopped arm (A)
  --baseline-summary  training_summary.json of the baseline (B)
  --output            JSON path
OUTPUT (JSON): A best floor + step, A plateau (tail-min) + plateaued flag, B val at A's step,
  B-beats-A-floor flag + ratio, persistent-gap flag, verdict.

Usage:
  PYTHONPATH=<round>/tools python <round>/tools/early_stop_vs_undertraining_confound.py \
    --early-summary <.../on/training_summary.json> --baseline-summary <.../off/training_summary.json> \
    --output out.json [--plateau-frac 0.2] [--plateau-tol 0.02]

Applicable when: any A/B comparison where the arms trained different numbers of steps and you
need to attribute the gap to the intervention vs the step budget. Paradigm-agnostic (any
training_summary.json with a val_loss history). Pair with matched_state_gain_vs_manifold_distance.py
(passing the baseline's intermediate step checkpoint) to also show the baseline-at-budget
behaves healthily, not just trains to lower loss.
"""
import json, argparse
import numpy as np


def load(p):
    d = json.load(open(p)); H = d["training_history"]; R = d["training_results"]
    return np.array(H["step"]), np.array(H["val_loss"]), R


def at_step(step, S, V):
    i = int(np.argmin(np.abs(S - step))); return float(V[i]), int(S[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--early-summary", required=True)
    ap.add_argument("--baseline-summary", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plateau-frac", type=float, default=0.2, help="tail fraction for plateau check")
    ap.add_argument("--plateau-tol", type=float, default=0.02,
                    help="tail-min not below (1-tol)*best => no further gains => plateaued")
    a = ap.parse_args()

    aS, aV, aR = load(a.early_summary)
    bS, bV, bR = load(a.baseline_summary)
    a_best = float(aR["best_val_loss"]); a_step = int(aR["best_step"])
    a_tail = aV[int((1 - a.plateau_frac) * len(aV)):]
    a_tail_min = float(a_tail.min()) if len(a_tail) else a_best
    # plateaued = training past the best did NOT keep improving val (tail flattened or rose),
    # i.e. tail-min is not appreciably below best => more steps would not reach a lower floor.
    plateaued = bool(a_tail_min >= (1 - a.plateau_tol) * a_best)
    b_at, b_at_step = at_step(a_step, bS, bV)
    b_beats = bool(b_at < a_best)
    ratio = float(a_best / b_at) if b_at > 0 else float("inf")
    # persistent floor gap = baseline's own best is below A's best (A cannot reach B's floor)
    persistent_gap = bool(float(bR["best_val_loss"]) < a_best)
    verdict = ("intrinsic_to_intervention" if (plateaued and persistent_gap and b_beats)
               else "undertraining_not_excluded")
    res = {"A_best_val": a_best, "A_best_step": a_step, "A_stopped_early": bool(aR.get("stopped_early")),
           "A_tail_min": a_tail_min, "A_plateaued": plateaued,
           "B_val_at_A_step": b_at, "B_step_used": b_at_step, "B_beats_A_floor": b_beats,
           "ratio_Abest_over_B_at_step": ratio,
           "B_best_val": float(bR["best_val_loss"]), "persistent_floor_gap": persistent_gap,
           "verdict": verdict}
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
