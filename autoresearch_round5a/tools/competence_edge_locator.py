#!/usr/bin/env python3
"""competence_edge_locator.py

Locate the "upper competence edge" of a navigation policy on a density sweep and
test whether a tuning knob RELOCATED that edge up/down a density step
(the coverage-window-shift discriminator).

Given a success-band vector over an ordered density sweep, the competence edge is
the density TRANSITION with the steepest success drop (the cliff). Comparing a
baseline vector to a tuned vector tells you whether the cliff moved: if a tuning
lever slid the policy's competence window up one density step, the baseline's
steepest-drop transition will flatten and a new steepest drop appears one step
higher. That is exactly the signature that separated "coverage-window-shift" from
"genuine density-invariance" in d10-B1 (entropy tune).

Promoted from d10-B1 scratchpad/reanalysis_turn_3.py, cliff-relocation half ONLY
(the close-range modulation index in that script was confounded by obstacle
occupancy and is intentionally NOT included).

INPUT (CLI), two ways to supply the tuned bands:
  --densities      comma list of densities (floats), ascending
                   (default 0.01,0.02,0.04,0.08,0.12,0.16)
  --baseline-bands comma list of baseline success % (one per density)   [required]
  --tuned-bands    comma list of tuned success %   (one per density)
        OR
  --eval-dir       a V5 eval bundle; tuned bands are read as the N-seed mean
                   success_rate from <eval-dir>/seed_<S>/density/intensity_<DEN>/metrics.json
  --seeds          comma list (default 1,2,3), used only with --eval-dir
  --output         path to write JSON summary    [required]

OUTPUT: prints the per-transition drops for both vectors, names each vector's
steepest-drop transition (its competence edge), and reports whether the edge
relocated (and by how many density steps). Writes a JSON dict.
"""
import argparse, json, os
import numpy as np


def _token(d):
    # 0.12 -> "0_12", 0.01 -> "0_01"
    return ("%g" % d).replace(".", "_")


def _read_eval_bands(eval_dir, seeds, dens):
    bands = []
    for d in dens:
        tok = _token(d)
        vals = []
        for s in seeds:
            mp = os.path.join(eval_dir, f"seed_{s}", "density", f"intensity_{tok}", "metrics.json")
            m = json.load(open(mp))
            vals.append(m.get("metrics", m)["success_rate"] * 100.0)
        bands.append(float(np.mean(vals)))
    return bands


def _edge(dens, bands):
    """Return (transition_index, (d_lo,d_hi), drop) for the steepest success drop."""
    drops = [bands[i] - bands[i + 1] for i in range(len(bands) - 1)]
    i = int(np.argmax(drops))
    return i, (dens[i], dens[i + 1]), drops[i], drops


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--densities", default="0.01,0.02,0.04,0.08,0.12,0.16")
    ap.add_argument("--baseline-bands", required=True)
    ap.add_argument("--tuned-bands", default=None)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    dens = [float(x) for x in a.densities.split(",")]
    base = [float(x) for x in a.baseline_bands.split(",")]
    assert len(base) == len(dens), "baseline-bands must match densities"

    if a.tuned_bands:
        tuned = [float(x) for x in a.tuned_bands.split(",")]
    elif a.eval_dir:
        seeds = [s.strip() for s in a.seeds.split(",") if s.strip()]
        tuned = _read_eval_bands(a.eval_dir, seeds, dens)
    else:
        ap.error("supply either --tuned-bands or --eval-dir")
    assert len(tuned) == len(dens)

    bi, btr, bdrop, bdrops = _edge(dens, base)
    ti, ttr, tdrop, tdrops = _edge(dens, tuned)
    step_shift = ti - bi  # +ve = edge moved to higher density (window slid up)

    print("density:   ", "  ".join(f"{d:>5g}" for d in dens))
    print("baseline:  ", "  ".join(f"{v:5.1f}" for v in base))
    print("tuned:     ", "  ".join(f"{v:5.1f}" for v in tuned))
    print("\nper-transition success drop (baseline | tuned):")
    for i in range(len(dens) - 1):
        print(f"  {dens[i]:g}->{dens[i+1]:g}:  {bdrops[i]:+6.1f}  | {tdrops[i]:+6.1f}")
    print(f"\nbaseline competence edge (steepest drop): {btr[0]:g}->{btr[1]:g}  ({bdrop:+.1f} pp)")
    print(f"tuned    competence edge (steepest drop): {ttr[0]:g}->{ttr[1]:g}  ({tdrop:+.1f} pp)")
    if step_shift > 0:
        verdict = f"edge RELOCATED UP {step_shift} density step(s) — consistent with a window-shift (competence broadened upward)"
    elif step_shift < 0:
        verdict = f"edge RELOCATED DOWN {-step_shift} density step(s) — competence narrowed"
    else:
        verdict = "edge did NOT relocate — same competence edge transition (no window shift at the cliff level)"
    print(f"\nVERDICT: {verdict}")

    out = {"densities": dens, "baseline_bands": base, "tuned_bands": tuned,
           "baseline_drops": [round(x, 2) for x in bdrops],
           "tuned_drops": [round(x, 2) for x in tdrops],
           "baseline_edge": {"transition": [btr[0], btr[1]], "drop": round(bdrop, 2)},
           "tuned_edge": {"transition": [ttr[0], ttr[1]], "drop": round(tdrop, 2)},
           "edge_step_shift": step_shift, "verdict": verdict}
    json.dump(out, open(a.output, "w"), indent=2)
    print(f"Wrote {a.output}")


if __name__ == "__main__":
    main()
