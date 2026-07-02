#!/usr/bin/env python3
"""Summarize the G1 eval-determinism run.

For each of the N runs under {results_base}/g1_pure_rl_run_{i}/density/,
compute the composite score via tools/compute_composite_score.py, then
print:

  * composite per run
  * composite spread (max − min) — the headline number G1 cares about
  * per-density success-rate spread (max − min) — to localise any drift

Pass criterion: composite spread < 0.3 pp.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
COMPOSITE_TOOL = REPO_ROOT / "autoresearch_round5b/tools/compute_composite_score.py"

PASS_THRESHOLD_PP = 0.3


def compute_one(run_dir: Path) -> dict:
    """Run compute_composite_score.py against run_dir/density and load the JSON."""
    eval_dir = run_dir / "density"
    out = run_dir / "composite.json"
    subprocess.run(
        ["python", str(COMPOSITE_TOOL),
         "--eval-dir", str(eval_dir),
         "--output", str(out)],
        check=True,
        cwd=str(REPO_ROOT),
    )
    return json.loads(out.read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--results-base", required=True, type=Path,
                   help="e.g. experiment_for_paper/round5-V5-env/generalizability")
    p.add_argument("--runs", required=True, type=int)
    p.add_argument("--run-name-prefix", default="g1_pure_rl_run_")
    args = p.parse_args()

    composites = []           # list of (run_idx, composite)
    sr_by_density: dict[float, list[tuple[int, float]]] = {}

    for i in range(1, args.runs + 1):
        run_dir = (REPO_ROOT / args.results_base / f"{args.run_name_prefix}{i}").resolve()
        if not (run_dir / "density").is_dir():
            print(f"WARN: run {i} missing — {run_dir/'density'} does not exist", file=sys.stderr)
            continue
        result = compute_one(run_dir)
        composite = result["composite_truthful"]["value"]
        composites.append((i, composite))
        for row in result["rows"]:
            sr_by_density.setdefault(row["density"], []).append((i, row["success_rate"]))

    if not composites:
        print("ERROR: no run results found.", file=sys.stderr)
        return 2

    print()
    print("=" * 70)
    print("G1: composite-score spread across identical reruns")
    print("=" * 70)
    print(f"{'run':>4}   {'composite (%)':>14}")
    for i, c in composites:
        print(f"{i:>4}   {c:>14.4f}")
    values = [c for _, c in composites]
    spread = max(values) - min(values)
    mean = sum(values) / len(values)
    print()
    print(f"n = {len(values)}")
    print(f"mean composite : {mean:.4f}")
    print(f"min composite  : {min(values):.4f}")
    print(f"max composite  : {max(values):.4f}")
    print(f"spread (max−min): {spread:.4f} pp")
    print(f"threshold       : {PASS_THRESHOLD_PP} pp")
    print()

    print("Per-density success-rate spread:")
    print(f"{'density':>8}  {'min':>7}  {'max':>7}  {'spread':>7}")
    for d in sorted(sr_by_density):
        vals = [v for _, v in sr_by_density[d]]
        print(f"{d:>8.2f}  {min(vals):>7.3f}  {max(vals):>7.3f}  {max(vals)-min(vals):>7.3f}")

    print()
    if spread < PASS_THRESHOLD_PP:
        print(f"PASS: composite spread {spread:.4f} pp < {PASS_THRESHOLD_PP} pp threshold.")
        return 0
    print(f"FAIL: composite spread {spread:.4f} pp ≥ {PASS_THRESHOLD_PP} pp threshold.")
    print("Diagnose: --xla_gpu_deterministic_ops=true, RNG key pinning across "
          "eval episodes, MJX state initialization.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
