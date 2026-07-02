#!/usr/bin/env python3
"""Compute weighted composite score over a density sweep, with optional
mean imputation for missing densities.

Drop-in replacement for the broken Round 2 `score_experiment.py` (which
imports `from configs.scoring import ...` against a `configs/` package
that no longer exists).

Default weights (autoresearch_round2 V5 generalizability convention):
  d=0.01: 1.0   d=0.02: 1.0   d=0.04: 1.0
  d=0.08: 1.5   d=0.12: 2.0   d=0.16: 2.5
  full denominator = 9.0

Imputation: when a density's eval is missing, this tool can compute an
imputed value as the mean of its neighbouring densities (e.g. d=0.12 missing
→ impute as mean(d=0.08, d=0.16)). Both the truthful (5-density, denom 7.0)
and imputed (6-density, denom 9.0) composites are reported. The truthful
number should be cited; the imputed number is provided only for visual
comparison with cards that have all 6 densities.

Originated from B0-E02 round 3 (turn pre-1): the canonical Round 5 sweep
for privileged_rl skipped d=0.12, so the card needed both numbers to align
with the broader 6-density convention.

Applicable when:
  - Need to compute composite from a directory of `intensity_X_YY/metrics.json`
    sub-evals (the standard generalizability layout).
  - Some densities may be missing — impute for visual comparison only.
  - Flexible weights via JSON or CLI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_WEIGHTS = {0.01: 1.0, 0.02: 1.0, 0.04: 1.0,
                   0.08: 1.5, 0.12: 2.0, 0.16: 2.5}


def density_to_subdir(d: float) -> str:
    """Convert e.g. 0.04 → 'intensity_0_04' (the RL/main.py-evaluate layout)."""
    s = f"{d:.2f}"  # '0.04'
    return f"intensity_{s.replace('.', '_')}"


def _density_subdir_candidates(d: float) -> list[str]:
    """All density-subdir names the three eval harnesses produce.

    - RL / main.py-evaluate (evaluator.py): 'intensity_0_04'
    - PIL / eval_forest_student.py:          'density_0.04'
    - offline / eval_offline_rl.py:          'd_0.04'
    """
    s2 = f"{d:.2f}"               # '0.04'
    s2u = s2.replace('.', '_')    # '0_04'
    return [f"intensity_{s2u}", f"density_{s2}", f"density_{s2u}",
            f"d_{s2}", f"d_{s2u}"]


def load_metric(eval_root: Path, density: float):
    """Return (metrics_dict, scale) or (None, None).

    scale normalizes success/collision/etc. to PERCENT:
    - metrics.json (RL layout) stores fractions in [0,1]  -> scale 100.0
    - evaluation_results.json (PIL/offline) stores percent [0,100] -> scale 1.0
    Detection is by FILE TYPE, not by value (unambiguous; a 0-100 value of 1.0
    would otherwise be indistinguishable from a 0-1 value of 1.0).
    """
    for sub in _density_subdir_candidates(density):
        d_dir = eval_root / sub
        if not d_dir.is_dir():
            continue
        for fn, scale in (("metrics.json", 100.0), ("evaluation_results.json", 1.0)):
            f = d_dir / fn
            if f.exists():
                with open(f) as h:
                    return json.load(h), scale
    return None, None


def compute(eval_root: Path, weights: dict[float, float],
            impute_missing_neighbors: bool = True) -> dict:
    rows = []
    densities_present = []
    densities_missing = []
    for d in sorted(weights):
        m, scale = load_metric(eval_root, d)
        if m is None:
            densities_missing.append(d)
            continue
        # Standard nesting: data['metrics']['success_rate']; scale normalizes to percent
        metrics = m.get("metrics", m)
        rows.append({
            "density": d,
            "success_rate": float(metrics["success_rate"]) * scale,
            "collision_rate": float(metrics.get("collision_rate", 0.0)) * scale,
            "timeout_rate": float(metrics.get("timeout_rate", 0.0)) * scale,
            "fall_rate": float(metrics.get("fall_rate", 0.0)) * scale,
            "weight": weights[d],
            "imputed": False,
        })
        densities_present.append(d)

    truthful_num = sum(r["weight"] * r["success_rate"] for r in rows)
    truthful_den = sum(r["weight"] for r in rows)
    truthful = truthful_num / truthful_den if truthful_den else 0.0

    rows_imputed = list(rows)
    imputed_used = False
    if impute_missing_neighbors:
        sr_by_d = {r["density"]: r["success_rate"] for r in rows}
        sorted_d = sorted(weights)
        for d_miss in densities_missing:
            i = sorted_d.index(d_miss)
            lower = next((sorted_d[j] for j in range(i - 1, -1, -1)
                          if sorted_d[j] in sr_by_d), None)
            upper = next((sorted_d[j] for j in range(i + 1, len(sorted_d))
                          if sorted_d[j] in sr_by_d), None)
            if lower is not None and upper is not None:
                imp = 0.5 * (sr_by_d[lower] + sr_by_d[upper])
                rows_imputed.append({"density": d_miss, "success_rate": imp,
                                     "weight": weights[d_miss], "imputed": True,
                                     "collision_rate": None, "timeout_rate": None,
                                     "fall_rate": None})
                imputed_used = True

    rows_imputed.sort(key=lambda r: r["density"])
    imputed_num = sum(r["weight"] * r["success_rate"] for r in rows_imputed)
    imputed_den = sum(r["weight"] for r in rows_imputed)
    imputed = imputed_num / imputed_den if imputed_den else 0.0

    return {
        "eval_root": str(eval_root),
        "weights": {str(k): v for k, v in weights.items()},
        "densities_present": densities_present,
        "densities_missing": densities_missing,
        "rows": rows_imputed,
        "composite_truthful": {
            "value": truthful, "denom": truthful_den,
            "n_densities": len(rows),
        },
        "composite_imputed": {
            "value": imputed if imputed_used else None,
            "denom": imputed_den if imputed_used else None,
            "n_densities": len(rows_imputed) if imputed_used else None,
            "imputed_densities": [r["density"] for r in rows_imputed if r.get("imputed")],
            "note": ("imputation: missing densities filled as mean of nearest "
                     "present neighbours" if imputed_used
                     else "no imputation needed; all densities present"),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--eval-dir", required=True, type=Path,
                   help="Path to density sweep root (contains intensity_X_YY/ subdirs)")
    p.add_argument("--output", required=True, type=Path,
                   help="Output JSON path")
    p.add_argument("--weights", default=None,
                   help="Optional JSON file or string with {density: weight} mapping. "
                        "If omitted, uses Round 2 V5 default weights.")
    p.add_argument("--no-impute", action="store_true",
                   help="Disable mean-imputation of missing densities.")
    args = p.parse_args()

    if args.weights is None:
        weights = DEFAULT_WEIGHTS
    else:
        wp = Path(args.weights)
        if wp.exists():
            with open(wp) as f:
                weights = {float(k): float(v) for k, v in json.load(f).items()}
        else:
            weights = {float(k): float(v) for k, v in json.loads(args.weights).items()}

    result = compute(args.eval_dir, weights,
                     impute_missing_neighbors=not args.no_impute)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"Wrote {args.output}")

    print()
    print("=" * 70)
    print(f"COMPOSITE for {args.eval_dir.name}")
    print("=" * 70)
    print(f"{'density':>8} {'SR(%)':>7} {'coll%':>6} {'time%':>6} {'fall%':>6} "
          f"{'wt':>5} {'imputed':>8}")
    for r in result["rows"]:
        sr = f"{r['success_rate']:.2f}"
        coll = f"{r['collision_rate']:.2f}" if r.get("collision_rate") is not None else "n/a"
        to = f"{r['timeout_rate']:.2f}" if r.get("timeout_rate") is not None else "n/a"
        fa = f"{r['fall_rate']:.2f}" if r.get("fall_rate") is not None else "n/a"
        imp = "yes" if r.get("imputed") else "no"
        print(f"{r['density']:>8.2f} {sr:>7s} {coll:>6s} {to:>6s} {fa:>6s} "
              f"{r['weight']:>5.2f} {imp:>8s}")
    t = result["composite_truthful"]
    print()
    print(f"composite_truthful (denom={t['denom']:.1f}, n={t['n_densities']}) = {t['value']:.2f}")
    if result["composite_imputed"]["value"] is not None:
        ci = result["composite_imputed"]
        print(f"composite_imputed  (denom={ci['denom']:.1f}, n={ci['n_densities']}, "
              f"imputed={ci['imputed_densities']}) = {ci['value']:.2f}")


if __name__ == "__main__":
    main()
