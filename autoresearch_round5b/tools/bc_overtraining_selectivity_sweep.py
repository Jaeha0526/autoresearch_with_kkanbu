#!/usr/bin/env python3
"""bc_overtraining_selectivity_sweep.py

BC/PIL checkpoint-selection OVER-TRAINING diagnostic. Answers: as a BC/PIL control
student trains past some step, does its closed-loop composite track its demo-fit
(BC-MSE / val-loss), or does the BC objective DIVERGE from closed-loop OOD success
because the late-training optimizer keeps minimizing demo-MSE by adding FAR-field
LIDAR sensitivity while the NEAR-obstacle PROXIMITY SELECTIVITY (the signal that
drives high-density threading) plateaus/erodes?

It drives the inherited `mlp_student_jacobian_region_probe.py` across a checkpoint
sweep (one call per checkpoint, via subprocess so checkpoint/JAX state stays
isolated), extracts per-checkpoint LIDAR Frobenius, region share, BC-MSE, and the
near/far proximity ratio + quintile vector, joins them to a user-supplied
composite-vs-step curve, and reports Pearson + Spearman correlations of
(bc_mse, proximity_ratio, lidar_fro) vs composite across the sweep.

VERDICT logic (the pil_control-B2 mechanism, generalized): an over-training
selectivity-erosion regime is flagged when corr(bc_mse, composite) is NON-negative
(lower demo-MSE does NOT buy higher composite -> BC objective is not a faithful
proxy) AND corr(proximity_ratio, composite) is POSITIVE (composite follows the
near/far selectivity, which the late-training endgame erodes). In that regime,
val-loss / final-checkpoint selection under-selects and a closed-loop composite
SWEEP is necessary.

Input : a set of GPU-Orbax BC/PIL checkpoints (the per-step `checkpoints/{step}/`
        dirs), their integer steps, the matching closed-loop composite per step,
        and the demo hdf5.
Output: JSON with the per-checkpoint table + correlations + verdict; a printed table.

Usage:
  PYTHONPATH=<repo>/src JAX_PLATFORMS=cpu python \
    autoresearch_round5b/tools/bc_overtraining_selectivity_sweep.py \
      --checkpoints '<ck_a>,<ck_b>,...' --steps '100000,175000,...' \
      --composites '84.67,79.28,...' --demo data/imitation/forest/v3_clean.hdf5 \
      --output sweep.json \
      [--probe autoresearch_round5b/tools/mlp_student_jacobian_region_probe.py] \
      [--num-samples 800] [--hidden 512,256,128] [--obs-dim 66] \
      [--num-lidar 64] [--goal-dim 2]

Applicable when: deciding whether a BC/PIL (pil_control / pil_trajectory /
privileged-distillation core-MLP) checkpoint-selection faces a BC-fit-vs-OOD
divergence / over-training selectivity erosion -> i.e. whether closed-loop
composite-select (not val-loss `best/`) is necessary and where the OOD plateau
peaks. Promoted from pil_control-B2 Turn 2/3.
"""
import argparse, json, subprocess, sys, os
import numpy as np


def run_probe(probe, ckpt, demo, num_samples, hidden, obs_dim, num_lidar, goal_dim, out):
    cmd = [sys.executable, probe, "--checkpoint", ckpt, "--demo", demo,
           "--output", out, "--num-samples", str(num_samples),
           "--hidden", hidden, "--obs-dim", str(obs_dim),
           "--num-lidar", str(num_lidar), "--goal-dim", str(goal_dim)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out):
        raise RuntimeError(f"probe failed for {ckpt}:\n{r.stderr[-2000:]}")
    return json.load(open(out))


def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None, None
    pear = float(np.corrcoef(x, y)[0, 1])
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    spear = float(np.corrcoef(rx, ry)[0, 1])
    return pear, spear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True, help="comma-sep checkpoint dirs")
    ap.add_argument("--steps", required=True, help="comma-sep integer steps (aligned)")
    ap.add_argument("--composites", required=True, help="comma-sep closed-loop composite per step (aligned)")
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--probe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "mlp_student_jacobian_region_probe.py"))
    ap.add_argument("--num-samples", type=int, default=800)
    ap.add_argument("--hidden", default="512,256,128")
    ap.add_argument("--obs-dim", type=int, default=66)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--goal-dim", type=int, default=2)
    a = ap.parse_args()

    cks = [c for c in a.checkpoints.split(",") if c]
    steps = [int(s) for s in a.steps.split(",") if s != ""]
    comps = [float(s) for s in a.composites.split(",") if s != ""]
    assert len(cks) == len(steps) == len(comps), "checkpoints/steps/composites length mismatch"

    rows = []
    tmpdir = a.output + ".probes"
    os.makedirs(tmpdir, exist_ok=True)
    for ck, st in zip(cks, steps):
        out = os.path.join(tmpdir, f"probe_{st}.json")
        d = run_probe(a.probe, ck, a.demo, a.num_samples, a.hidden, a.obs_dim,
                      a.num_lidar, a.goal_dim, out)
        q = d["lidar_fro_by_proximity_quintile_near_to_far"]
        rows.append(dict(step=st,
                         bc_mse=d["bc_mse"],
                         lidar_fro=d["region_fro"]["lidar"],
                         lidar_share=d["region_share"]["lidar"],
                         goal_fro=d["region_fro"]["goal"],
                         prox_ratio=d["lidar_proximity_near_far_ratio"],
                         near=q[0], far=q[-1]))
    order = np.argsort(steps)
    rows = [rows[i] for i in order]; comps = [comps[i] for i in order]; steps = [steps[i] for i in order]

    bc = [r["bc_mse"] for r in rows]; pr = [r["prox_ratio"] for r in rows]; lf = [r["lidar_fro"] for r in rows]
    corr = {
        "bc_mse_vs_composite": dict(zip(("pearson", "spearman"), _corr(bc, comps))),
        "prox_ratio_vs_composite": dict(zip(("pearson", "spearman"), _corr(pr, comps))),
        "lidar_fro_vs_composite": dict(zip(("pearson", "spearman"), _corr(lf, comps))),
    }
    peak_i = int(np.argmax(comps))
    bc_p = corr["bc_mse_vs_composite"]["pearson"]
    pr_p = corr["prox_ratio_vs_composite"]["pearson"]
    overtrain = (bc_p is not None and pr_p is not None and bc_p >= -0.1 and pr_p > 0.1)
    verdict = ("OVER-TRAINING SELECTIVITY EROSION: lower BC-MSE does not buy composite "
               "(corr>=~0) and composite follows near/far LIDAR selectivity; composite-select "
               "(not val-loss/final) is necessary." if overtrain else
               "No clear BC-fit-vs-OOD divergence detected over this sweep.")

    result = dict(checkpoints=cks, steps=steps, composites=comps, table=rows,
                  correlations=corr, composite_peak_step=int(steps[peak_i]),
                  composite_peak=float(comps[peak_i]), overtraining_flag=bool(overtrain),
                  verdict=verdict)
    json.dump(result, open(a.output, "w"), indent=2)

    print(f"{'step':>8} {'composite':>10} {'bc_mse':>9} {'lidar_fro':>10} {'prox_ratio':>11} {'near':>7} {'far':>7}")
    for r, c in zip(rows, comps):
        print(f"{r['step']:8d} {c:10.2f} {r['bc_mse']:9.5f} {r['lidar_fro']:10.4f} "
              f"{r['prox_ratio']:11.3f} {r['near']:7.3f} {r['far']:7.3f}")
    print("\ncorrelations (Pearson, Spearman) across the sweep:")
    for k, v in corr.items():
        print(f"  {k:28s} pearson={v['pearson']}  spearman={v['spearman']}")
    print(f"\ncomposite peaks at step {steps[peak_i]} ({comps[peak_i]:.2f})")
    print("VERDICT:", verdict)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
