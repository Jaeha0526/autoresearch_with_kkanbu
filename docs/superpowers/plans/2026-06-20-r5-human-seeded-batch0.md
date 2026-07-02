# R5 Human-Seeded Batch 0 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional, human-seeded batch 0 to autoresearch Round 5 that seeds each of the 5 paradigm streams with its best manually-tuned policy as the anchor (baseline-to-beat), and make `program.md` consistent with the already-batch-0-aware subagents.

**Architecture:** Hand-author `state/anchors/{stream}.json` from existing on-disk eval metrics via a re-runnable tool (`seed_batch0.py`); add a no-overwrite guard so batch-1 never clobbers a batch-0 anchor; standardize `experiment_cards/` dir naming on `batch_{N}`; edit `program.md` narrative to document the batch-0 path. No GPU/training now; PIL 6-density and pure/priv 0.12 re-evals are queued for VPN.

**Tech Stack:** Python 3.11 (stdlib + `scipy.stats.bootstrap` for the 3-seed CI), markdown/JSON docs, `git`.

**Source spec:** `docs/superpowers/specs/2026-06-20-r5-human-seeded-batch0-design.md`

## Global Constraints

- Repo root: `<home>/playground_test`; all paths relative to it.
- Round root: `autoresearch_round5/` (referred to as `${ROUND_ROOT}` in subagents).
- The 5 paradigm streams: `pure_rl`, `privileged_rl`, `offline_rl`, `pil_control`, `pil_trajectory`. Derived streams `d06–d11` get **no** batch 0.
- Success values: store everything in the anchor as **percent (0–100)**. offline_rl `evaluation_results.json` is already percent; generalizability/v3_vs_v5 `metrics.json` is a fraction (×100 needed).
- Standard R5 eval condition = `circle_radius=0.3`. Never use the `room_size/` (radius 1.0) subdir for pure/priv.
- Action-history length is a free knob for all 5 paradigm streams; `obs_dim` in an anchor is provenance only.
- `experiment_cards/` dirs use `batch_{N}` (underscore). It is currently empty (no migration).
- Do not retrain or run GPU evals in this plan. Mark VPN-queued items explicitly.
- Branch: `r5-batch0` (already created; spec already committed there).

### Anchor source-of-truth table (verbatim, from the spec §4.3)

| stream | source glob | format | checkpoint (provenance) | obs | seeds | densities |
|---|---|---|---|---|---|---|
| `offline_rl` | `experiment_for_paper/round5-V5-env/offline_rl_mixed_quality/results/k0_f21_s{1,42,7}/d_{0.01,0.02,0.04,0.08,0.12,0.16}/evaluation_results.json` | percent | (cluster; retrain deferred) | 75D k=0/192 | 3 | 6/6 |
| `pure_rl` | `experiment_for_paper/round5-V5-env/generalizability/pure_rl_20260409_164236/density/intensity_0_{01,02,04,08,16}/metrics.json` | fraction | `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800` | 75D k=3 | 1 | 5/6 (no 0.12) |
| `privileged_rl` | `experiment_for_paper/round5-V5-env/generalizability/privileged_rl_20260409_164235/density/intensity_0_{01,02,04,08,16}/metrics.json` | fraction | `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000` | 75D k=3 | 1 | 5/6 (no 0.12) |
| `pil_control` | `autoresearch_round5/v3_vs_v5/eval_out/control_v3/density/intensity_0_04/metrics.json` | fraction | (cluster) `<cluster>/.../v3_vs_v5/control_v3/bc_training_20260605_124617/checkpoints/best` | 66D V3 | 1 | 1/6 (@0.04) |
| `pil_trajectory` | `autoresearch_round5/v3_vs_v5/eval_out/trajectory_v3/density/intensity_0_04/metrics.json` | fraction | (cluster) `<cluster>/.../v3_vs_v5/trajectory_v3/bc_trajectory_training_20260606_154503/checkpoints/best` | 66D V3 | 1 | 1/6 (@0.04) |

Expected anchor outputs (sanity targets): offline_rl composite ≈ **72.4** (per-seed ≈ [72.9, 73.1, 71.2]); pure_rl @0.04 = **96.0**, 5-density composite = mean(100,100,96,87,73)=**91.2**; privileged_rl @0.04 = **99.0**, 5-density composite = mean(99,100,99,91,64)=**90.6**; pil_control @0.04 = **95.0**; pil_trajectory @0.04 = **83.0**.

---

### Task 1: Standardize `experiment_cards/` dir naming on `batch_{N}`

Mechanical doc change so the brainstormer's glob and the card-write path agree, and the cards land at `experiment_cards/{stream}/batch_0/`.

**Files:**
- Modify: `autoresearch_round5/subagents/brainstormer.md` (line ~67)
- Modify: `autoresearch_round5/subagents/experiment-starter.md` (lines ~3, 13, 41, 101, 103, 168, 177, 215)
- Modify: `autoresearch_round5/subagents/experiment-initial-analyzer.md` (line ~42)
- Modify: `autoresearch_round5/subagents/experiment-mechanism-analyzer.md` (line ~43)
- Modify: `autoresearch_round5/subagents/experiment-debugger.md` (lines ~35, 54, 115, 183)
- Modify: `autoresearch_round5/subagents/experiment-builder.md` (lines ~55, 263)
- Modify: `autoresearch_round5/subagents/code-reviewer.md` (line ~40)
- Modify: `autoresearch_round5/program.md` (§10, lines ~503–512)

**Interfaces:**
- Produces: the canonical card path `experiment_cards/{stream}/batch_{N}/B{N}.json` used by all later tasks (batch-0 → `experiment_cards/{stream}/batch_0/B0.json`).

- [ ] **Step 1: Inventory every occurrence to change**

Run:
```bash
cd <home>/playground_test
grep -rnoE "experiment_cards/\{stream\}/batch\{N\}|experiment_cards/\{stream\}/batch\{0\.\.N-1\}|batch\{N\}/B\{N\}|batch\{0\.\.N-1\}/B" autoresearch_round5/program.md autoresearch_round5/subagents/*.md
```
Expected: the lines listed above, all using `batch{N}` / `batch{0..N-1}` (no underscore) in an `experiment_cards` context.

- [ ] **Step 2: Replace `experiment_cards` batch dirs to underscore form**

Only within `experiment_cards/...` references, change `batch{N}` → `batch_{N}` and `batch{0..N-1}` → `batch_{0..N-1}`. Do NOT touch `brainstormer/{stream}/batch_{N}` or `websearches/{stream}/batch_{N}` (already underscore), and do NOT touch prose like "batch 1" / "batch-1" / "batch_{N-1}".

Run (review each hit, then apply with your editor):
```bash
cd <home>/playground_test
# brainstormer glob: batch{0..N-1} -> batch_{0..N-1}
grep -n "experiment_cards/{stream}/batch{0..N-1}" autoresearch_round5/subagents/brainstormer.md
# all experiment_cards/{stream}/batch{N} -> batch_{N}
grep -rln "experiment_cards/{stream}/batch{N}" autoresearch_round5/
```
Apply edits in each file replacing the `experiment_cards` batch token with the underscore form.

- [ ] **Step 3: Verify no `experiment_cards` no-underscore batch refs remain**

Run:
```bash
cd <home>/playground_test
grep -rnE "experiment_cards/\{stream\}/batch\{[0-9N]" autoresearch_round5/ || echo "CLEAN: no no-underscore experiment_cards batch refs"
```
Expected: `CLEAN: ...` (no matches).

- [ ] **Step 4: Verify report/websearch dirs were left untouched**

Run:
```bash
cd <home>/playground_test
grep -rnE "brainstormer/\{stream\}/batch\{[0-9N]|websearches/\{stream\}/batch\{[0-9N]" autoresearch_round5/ || echo "CLEAN: report/websearch dirs still underscore"
```
Expected: `CLEAN: ...`.

- [ ] **Step 5: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/
git commit -m "R5: standardize experiment_cards dirs on batch_{N} (underscore)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: Add no-overwrite guard to `experiment-initial-analyzer` §3b

So a default-config batch-1 never clobbers a human-seeded batch-0 anchor.

**Files:**
- Modify: `autoresearch_round5/subagents/experiment-initial-analyzer.md` (§3b, ~lines 193–262)

**Interfaces:**
- Consumes: anchor file path `${ROUND_ROOT}/state/anchors/{stream}.json` (written by Task 5).
- Produces: the rule "batch-1 writes the anchor only if it does not already exist."

- [ ] **Step 1: Read the current §3b trigger and checklist**

Run:
```bash
cd <home>/playground_test
sed -n '193,262p' autoresearch_round5/subagents/experiment-initial-analyzer.md
```
Expected: the trigger `card.batch == 1 AND ...` and the "Otherwise ... do NOT write this file" clause, plus the checklist items.

- [ ] **Step 2: Edit the trigger to add the no-overwrite guard**

In the §3b trigger condition, append to the AND-chain:
`AND state/anchors/{stream}.json does NOT already exist`.
Then in the prose immediately under the trigger, add a sentence:

> **No-overwrite guard (human-seeded batch 0):** if `${ROUND_ROOT}/state/anchors/{stream}.json` already exists (e.g. written by a human-seeded batch 0), do NOT write or overwrite it — the batch-0 baseline remains the stream's anchor. Only write the anchor at batch-1 when no anchor file exists yet.

- [ ] **Step 3: Update the checklist items**

Change the checklist line that asserts "the 5 paradigm streams' batch-1 only" to read:
`- [ ] If trigger met (per §3b) AND no pre-existing anchor: ${ROUND_ROOT}/state/anchors/{stream}.json exists, non-empty`
and add:
`- [ ] If a batch-0 anchor pre-existed: it was left unmodified by this invocation`

- [ ] **Step 4: Verify the guard text is present**

Run:
```bash
cd <home>/playground_test
grep -n "No-overwrite guard\|already exist" autoresearch_round5/subagents/experiment-initial-analyzer.md
```
Expected: the new guard sentence appears.

- [ ] **Step 5: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/subagents/experiment-initial-analyzer.md
git commit -m "R5: experiment-initial-analyzer — don't overwrite a human-seeded batch-0 anchor

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: `program.md` narrative edits (batch-0 path + action-history knob)

Make the spec say what the machinery does, and record the action-history ruling.

**Files:**
- Modify: `autoresearch_round5/program.md` (§3 ~L58–76, L24, §4.5 ~L180–212, §5 ~L252–320, §12.x paradigm sections, L772)

**Interfaces:**
- Consumes: nothing.
- Produces: the documented batch-0 contract referenced by all reviewers.

- [ ] **Step 1: Edit §3 "What we're starting from"**

Find (verbatim):
```
The paradigm streams' batch-1 establishes Round 5's own
paradigm-self-calibrating anchors (§4.5).
```
Replace with:
```
Each paradigm stream's anchor is established by its **human-seeded batch 0**
where one is provided (the best manually-tuned policy for that stream), and
otherwise by its **batch-1** default-config run (§4.5). A batch-0 anchor, once
written, is not overwritten by batch-1.
```

- [ ] **Step 2: Edit the L24 summary line**

Find (verbatim): `Round 5 establishes its own anchors in the paradigm streams' batch-1.`
Replace with: `Round 5 establishes its own anchors via a human-seeded batch 0 where provided, else the paradigm streams' batch-1.`

- [ ] **Step 3: Edit §4.5 opening**

Find (verbatim):
```
Round 5 starts with **no inherited anchors**. Each paradigm stream's
**batch-1** establishes its anchor by running the paradigm at default
config through the **standard 1+2 seed protocol** (per §4.4 — no
exceptions).
```
Replace with:
```
Round 5 inherits no *numerical* anchors from R1–R4, but each paradigm stream
**may be human-seeded with a batch 0**: the best manually-tuned policy for that
stream, recorded as `state/anchors/{stream}.json` (the baseline-to-beat). Where
a stream has no batch 0, its **batch-1** establishes the anchor by running the
paradigm at default config through the **standard 1+2 seed protocol** (per §4.4).
A human-seeded batch-0 anchor is never overwritten by batch-1 (see
`experiment-initial-analyzer §3b`). Batch-0 anchors may be `single_seed` and/or
`provisional` (fewer than 6 densities); consumers must honor those flags and not
rank a provisional anchor against a full 6-density composite.
```

- [ ] **Step 4: Edit the §4.5 d10/d11 tuning row**

In the per-stream-class table, change the d10/d11 cell `batch-1: the assigned paradigm's batch-1 card` to `batch-1: the assigned paradigm's batch-0 card where present, else its batch-1 card`.

- [ ] **Step 5: Add the action-history knob note (§5 + §12.x)**

In §5 ("What CAN be changed"), add a bullet:
```
- **Action-history length is a per-stream knob for all 5 paradigm streams**
  (pure_rl, privileged_rl, offline_rl, pil_control, pil_trajectory). A stream's
  batch-0 anchor may use a different action-history dim (hence obs dim) than its
  later experiments; the anchor is compared as a composite number, not by obs dim.
```
Then in each of the five §12.x paradigm-convention subsections, add one line: `Action-history length is a permitted knob; the batch-0 anchor may differ in obs dim from later experiments.`

- [ ] **Step 6: Edit L772**

Find (verbatim): `omitted per §3 — R5 establishes its own anchors.`
Replace with: `omitted per §3 — R5 establishes its own anchors (human-seeded batch 0 where provided, else batch-1).`

- [ ] **Step 7: Verify no stale "no inherited anchors" / "batch-1 establishes" assertions remain**

Run:
```bash
cd <home>/playground_test
grep -nE "no inherited anchors|batch-1 establishes (its|round 5)" autoresearch_round5/program.md || echo "CLEAN: no stale anchor assertions"
```
Expected: `CLEAN: ...` (or only the new, qualified phrasings).

- [ ] **Step 8: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/program.md
git commit -m "R5 program.md: document human-seeded batch-0 anchors + action-history knob

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: `seed_batch0.py` tool (with tests)

Re-runnable tool that reads on-disk eval metrics and emits anchor JSONs + card part-5 blocks. Handles both metric formats, normalizes to percent, computes bootstrap CI for the 3-seed stream, and sets `single_seed`/`provisional` flags.

**Files:**
- Create: `autoresearch_round5/tools/seed_batch0.py`
- Create: `autoresearch_round5/tools/test_seed_batch0.py`

**Interfaces:**
- Produces:
  - `load_success_pct(path: str) -> float` — reads one eval JSON (either schema), returns success as percent (0–100).
  - `composite(per_density: dict[str, float]) -> float` — mean of present-density success percents.
  - `bootstrap_ci(per_seed_composites: list[float]) -> tuple[float, float]` — percentile bootstrap 95% CI (returns `(mean, mean)` if `len==1`).
  - `build_anchor(stream: str, spec: dict) -> dict` — returns the anchor dict (schema in spec §5).
  - CLI `python autoresearch_round5/tools/seed_batch0.py --write` — writes all 5 `state/anchors/{stream}.json` + prints a summary table.

- [ ] **Step 1: Write the failing tests**

Create `autoresearch_round5/tools/test_seed_batch0.py`:
```python
import math
import seed_batch0 as sb

def test_load_percent_schema(tmp_path):
    import json
    f = tmp_path / "evaluation_results.json"
    f.write_text(json.dumps({"metrics": {"success_rate": 94.0}}))
    assert sb.load_success_pct(str(f)) == 94.0

def test_load_fraction_schema(tmp_path):
    import json
    f = tmp_path / "metrics.json"
    f.write_text(json.dumps({"metrics": {"success_rate": 0.96}}))
    assert sb.load_success_pct(str(f)) == 96.0

def test_composite_mean():
    pd = {"0.01": 97.5, "0.02": 99.0, "0.04": 94.0, "0.08": 71.5, "0.12": 44.5, "0.16": 31.0}
    assert abs(sb.composite(pd) - 72.9166) < 1e-3

def test_bootstrap_single_seed_returns_mean():
    lo, hi = sb.bootstrap_ci([91.2])
    assert lo == 91.2 and hi == 91.2

def test_bootstrap_three_seed_brackets_mean():
    comps = [72.9, 73.1, 71.2]
    lo, hi = sb.bootstrap_ci(comps)
    mean = sum(comps) / 3
    assert lo <= mean <= hi

def test_provisional_flag_when_missing_density():
    a = sb.build_anchor("pure_rl", {
        "per_seed": [{"0.01": 100.0, "0.02": 100.0, "0.04": 96.0, "0.08": 87.0, "0.16": 73.0}],
        "obs_dim": 75, "checkpoint": "x", "source_card": "pure_rl-B0",
    })
    assert a["provisional"] is True
    assert "0.12" not in a["densities_present"]
    assert a["single_seed"] is True

def test_full_density_three_seed_not_provisional():
    seeds = [
        {"0.01":97.5,"0.02":99.0,"0.04":94.0,"0.08":71.5,"0.12":44.5,"0.16":31.0},
        {"0.01":97.5,"0.02":98.5,"0.04":95.0,"0.08":71.0,"0.12":43.5,"0.16":33.0},
        {"0.01":98.0,"0.02":97.5,"0.04":94.0,"0.08":66.0,"0.12":43.0,"0.16":28.5},
    ]
    a = sb.build_anchor("offline_rl", {"per_seed": seeds, "obs_dim": 75, "checkpoint": "y", "source_card": "offline_rl-B0"})
    assert a["provisional"] is False
    assert a["single_seed"] is False
    assert abs(a["composite_mean"] - 72.4) < 0.3
    assert a["seeds_used"] == [1, 42, 7] or len(a["per_seed_composite"]) == 3
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:
```bash
cd <home>/playground_test && source activate.sh
cd autoresearch_round5/tools && python -m pytest test_seed_batch0.py -v
```
Expected: FAIL with `ModuleNotFoundError: No module named 'seed_batch0'` (or collection error).

- [ ] **Step 3: Implement `seed_batch0.py`**

Create `autoresearch_round5/tools/seed_batch0.py`:
```python
"""Seed Round 5 human-seeded batch-0 anchors from on-disk eval metrics.

Reads the source eval JSONs (two schemas: offline_rl evaluation_results.json in
percent; metrics.json in fraction), normalizes to percent, computes per-density
and composite success, attaches a percentile-bootstrap CI for multi-seed
streams, and writes state/anchors/{stream}.json. Re-runnable: rerun after the
VPN-queued re-evals (pure/priv 0.12; PIL 6-density) to upgrade provisional anchors.
"""
from __future__ import annotations
import glob, json, os, datetime

ROUND_ROOT = os.path.join(os.path.dirname(__file__), "..")
REPO = os.path.abspath(os.path.join(ROUND_ROOT, ".."))
ALL_DENSITIES = ["0.01", "0.02", "0.04", "0.08", "0.12", "0.16"]


def load_success_pct(path: str) -> float:
    m = json.load(open(path))["metrics"]["success_rate"]
    return float(m) * 100.0 if m <= 1.0 else float(m)


def composite(per_density: dict) -> float:
    vals = [per_density[d] for d in per_density]
    return sum(vals) / len(vals)


def bootstrap_ci(per_seed_composites: list) -> tuple:
    if len(per_seed_composites) < 2:
        v = per_seed_composites[0]
        return (v, v)
    import numpy as np
    from scipy.stats import bootstrap
    data = (np.array(per_seed_composites),)
    res = bootstrap(data, np.mean, n_resamples=1000, method="percentile",
                    confidence_level=0.95, random_state=0)
    return (float(res.confidence_interval.low), float(res.confidence_interval.high))


def build_anchor(stream: str, spec: dict) -> dict:
    per_seed = spec["per_seed"]               # list of {density: pct}
    present = [d for d in ALL_DENSITIES if d in per_seed[0]]
    per_seed_comp = [composite(s) for s in per_seed]
    mean = sum(per_seed_comp) / len(per_seed_comp)
    lo, hi = bootstrap_ci(per_seed_comp)
    pdsr = {}
    for d in present:
        col = [s[d] for s in per_seed]
        m = sum(col) / len(col)
        dlo, dhi = bootstrap_ci(col)
        pdsr[d] = {"mean": m, "ci_lower": dlo, "ci_upper": dhi}
    return {
        "stream": stream,
        "composite_mean": mean,
        "composite_ci_lower": lo,
        "composite_ci_upper": hi,
        "per_density_success_rates": pdsr,
        "per_seed_composite": per_seed_comp,
        "seeds_used": spec.get("seeds_used", list(range(1, len(per_seed) + 1))),
        "created_at": spec.get("created_at", "1970-01-01T00:00:00Z"),
        "source": "batch_0",
        "source_card": spec["source_card"],
        "obs_dim": spec["obs_dim"],
        "single_seed": len(per_seed) == 1,
        "provisional": len(present) < len(ALL_DENSITIES),
        "densities_present": present,
        "checkpoint": spec["checkpoint"],
    }


# ---- source wiring (paths from the plan's Global Constraints table) ----
def _gen_metrics(run, dens):
    return os.path.join(REPO, "experiment_for_paper/round5-V5-env/generalizability",
                        run, "density", f"intensity_0_{dens.split('.')[1]}", "metrics.json")

def _offline(seed, dens):
    g = glob.glob(os.path.join(REPO,
        "experiment_for_paper/round5-V5-env/offline_rl_mixed_quality/results",
        f"k0_f21_s{seed}", f"d_{dens}", "*.json"))
    return g[0]

def _v3(cell):
    return os.path.join(REPO, "autoresearch_round5/v3_vs_v5/eval_out", cell,
                        "density", "intensity_0_04", "metrics.json")


def collect() -> dict:
    out = {}
    # offline_rl: 3 seeds x 6 densities
    seeds = []
    for s in (1, 42, 7):
        seeds.append({d: load_success_pct(_offline(s, d)) for d in ALL_DENSITIES})
    out["offline_rl"] = {"per_seed": seeds, "seeds_used": [1, 42, 7], "obs_dim": 75,
                         "source_card": "offline_rl-B0",
                         "checkpoint": "(cluster; retrain deferred) offline_rl_mixed_quality k0_f21"}
    # pure_rl / privileged_rl: single seed, 5 densities (no 0.12)
    pres5 = [d for d in ALL_DENSITIES if d != "0.12"]
    out["pure_rl"] = {"per_seed": [{d: load_success_pct(_gen_metrics("pure_rl_20260409_164236", d)) for d in pres5}],
                      "seeds_used": [2024], "obs_dim": 75, "source_card": "pure_rl-B0",
                      "checkpoint": "data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800"}
    out["privileged_rl"] = {"per_seed": [{d: load_success_pct(_gen_metrics("privileged_rl_20260409_164235", d)) for d in pres5}],
                            "seeds_used": [2024], "obs_dim": 75, "source_card": "privileged_rl-B0",
                            "checkpoint": "data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000"}
    # pil_control / pil_trajectory: single seed, @0.04 only
    out["pil_control"] = {"per_seed": [{"0.04": load_success_pct(_v3("control_v3"))}],
                          "seeds_used": [2024], "obs_dim": 66, "source_card": "pil_control-B0",
                          "checkpoint": "(cluster) <cluster>/.../v3_vs_v5/control_v3/bc_training_20260605_124617/checkpoints/best"}
    out["pil_trajectory"] = {"per_seed": [{"0.04": load_success_pct(_v3("trajectory_v3"))}],
                             "seeds_used": [2024], "obs_dim": 66, "source_card": "pil_trajectory-B0",
                             "checkpoint": "(cluster) <cluster>/.../v3_vs_v5/trajectory_v3/bc_trajectory_training_20260606_154503/checkpoints/best"}
    return out


def main(write: bool):
    specs = collect()
    rows = []
    for stream, spec in specs.items():
        a = build_anchor(stream, spec)
        rows.append((stream, round(a["composite_mean"], 1), a["single_seed"], a["provisional"], a["densities_present"]))
        if write:
            d = os.path.join(ROUND_ROOT, "state", "anchors")
            os.makedirs(d, exist_ok=True)
            json.dump(a, open(os.path.join(d, f"{stream}.json"), "w"), indent=2)
    print(f"{'stream':16} {'comp':>6} {'1seed':>6} {'prov':>5}  densities")
    for r in rows:
        print(f"{r[0]:16} {r[1]:6} {str(r[2]):>6} {str(r[3]):>5}  {r[4]}")


if __name__ == "__main__":
    import sys
    main(write="--write" in sys.argv)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run:
```bash
cd <home>/playground_test && source activate.sh
cd autoresearch_round5/tools && python -m pytest test_seed_batch0.py -v
```
Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/tools/seed_batch0.py autoresearch_round5/tools/test_seed_batch0.py
git commit -m "R5: add seed_batch0.py tool + tests for batch-0 anchor generation

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 5: Generate + validate the 5 anchor JSONs

**Files:**
- Create: `autoresearch_round5/state/anchors/{pure_rl,privileged_rl,offline_rl,pil_control,pil_trajectory}.json`

**Interfaces:**
- Consumes: `seed_batch0.py` (Task 4).
- Produces: the 5 anchor files read by the loop's brainstormer (`glob state/anchors/*.json`).

- [ ] **Step 1: Run the tool with `--write` and inspect the summary**

Run:
```bash
cd <home>/playground_test && source activate.sh
python autoresearch_round5/tools/seed_batch0.py --write
```
Expected (composites ≈): `offline_rl 72.4 / single=False / prov=False`; `pure_rl 91.2 / True / True`; `privileged_rl 90.6 / True / True`; `pil_control 95.0 / True / True`; `pil_trajectory 83.0 / True / True`.

- [ ] **Step 2: Validate each anchor JSON has the required keys + flags**

Run:
```bash
cd <home>/playground_test
python - <<'PY'
import json, glob
req = {"stream","composite_mean","composite_ci_lower","composite_ci_upper",
       "per_density_success_rates","per_seed_composite","seeds_used","created_at",
       "source","source_card","obs_dim","single_seed","provisional","densities_present","checkpoint"}
for f in sorted(glob.glob("autoresearch_round5/state/anchors/*.json")):
    a = json.load(open(f))
    missing = req - set(a)
    assert not missing, f"{f} missing {missing}"
    assert a["source"] == "batch_0"
    print(f"OK {a['stream']:16} comp={a['composite_mean']:.1f} prov={a['provisional']} dens={a['densities_present']}")
print("ALL ANCHORS VALID")
PY
```
Expected: 5 `OK ...` lines + `ALL ANCHORS VALID`.

- [ ] **Step 3: Spot-check offline_rl CI is a real interval (3-seed)**

Run:
```bash
cd <home>/playground_test
python -c "import json;a=json.load(open('autoresearch_round5/state/anchors/offline_rl.json'));print(a['composite_ci_lower'],a['composite_mean'],a['composite_ci_upper']);assert a['composite_ci_lower']<a['composite_mean']<a['composite_ci_upper']"
```
Expected: lower < mean < upper (a non-degenerate CI).

- [ ] **Step 4: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/state/anchors/
git commit -m "R5: seed batch-0 anchors for all 5 paradigm streams

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 6: Write the 5 batch-0 brainstormer reports

Human-seeded reports so `experiment-starter`'s batch-0 exception is satisfied and the recipe is captured.

**Files:**
- Create: `autoresearch_round5/brainstormer/{stream}/batch_0/report.md` (5 files)

**Interfaces:**
- Produces: the slot-format report each card's parts 1–4 transcribe from.

- [ ] **Step 1: Write `offline_rl/batch_0/report.md`**

Create `autoresearch_round5/brainstormer/offline_rl/batch_0/report.md`:
```markdown
# Brainstormer Report — Stream `offline_rl`, Batch 0 (human-seeded)

## Slot 1
- **Category:** offline_rl / IQL mixed-quality (A*-path_following)
- **Motivation:** Seed the offline_rl anchor with the best manually-tuned IQL recipe from the mixed-quality study — the strongest reproducible offline-RL baseline we have, so batch-1+ tries to beat it.
- **Concrete config:** IQL, V5 75D obs, action_history_dim=0 (fused 192), LIDAR-attention actor; A*-tied `path_following` reward; stability fix (`log_std_min=-5` + policy grad-clip 1.0); dataset = `astar_traj_frac_f21.hdf5` (21% failures); expectile 0.7, temperature 3.0, lr 3e-4 cosine, batch 256, 600k steps. Source: `experiment_for_paper/round5-V5-env/offline_rl_mixed_quality` (k0_f21 sweep, 3 seeds).
- **Expected outcome:** composite ≈ 72.4 ± 0.9 over the 6-density sweep; @0.04 ≈ 94.3%.
- **Expected falsification:** if a re-run at this recipe scores < ~68 composite across 3 seeds, the anchor is not reproducible.
```

- [ ] **Step 2: Write `pure_rl/batch_0/report.md`**

Create `autoresearch_round5/brainstormer/pure_rl/batch_0/report.md`:
```markdown
# Brainstormer Report — Stream `pure_rl`, Batch 0 (human-seeded)

## Slot 1
- **Category:** pure_rl / PPO V5 baseline
- **Motivation:** Seed the pure_rl anchor with the best manually-tuned PPO policy (V5 75D), as the baseline-to-beat.
- **Concrete config:** brax PPO, V5 75D obs (k=3), policy/value [512,256,128]; standard (non-curriculum) training at density 0.04; checkpoint `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800` (1e9-step restore-continuation). Eval at standard `circle_radius=0.3`.
- **Expected outcome:** @0.04 = 96%; provisional 5-density composite ≈ 91.2 (0.12 re-eval pending VPN).
- **Expected falsification:** if a confirmatory re-eval at radius 0.3 scores < ~90% @0.04, the single-seed number was optimistic.
```

- [ ] **Step 3: Write `privileged_rl/batch_0/report.md`**

Create `autoresearch_round5/brainstormer/privileged_rl/batch_0/report.md`:
```markdown
# Brainstormer Report — Stream `privileged_rl`, Batch 0 (human-seeded)

## Slot 1
- **Category:** privileged_rl / asymmetric PPO V5 baseline
- **Motivation:** Seed the privileged_rl anchor with the best manually-tuned privileged policy (V5 75D).
- **Concrete config:** brax PPO (privileged critic), V5 75D obs (k=3); standard (non-curriculum) training at density 0.04; checkpoint `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000`. Eval at standard `circle_radius=0.3`.
- **Expected outcome:** @0.04 = 99%; provisional 5-density composite ≈ 90.6 (0.12 re-eval pending VPN).
- **Expected falsification:** if a confirmatory re-eval at radius 0.3 scores < ~92% @0.04, the single-seed number was optimistic.
```

- [ ] **Step 4: Write `pil_control/batch_0/report.md`**

Create `autoresearch_round5/brainstormer/pil_control/batch_0/report.md`:
```markdown
# Brainstormer Report — Stream `pil_control`, Batch 0 (human-seeded)

## Slot 1
- **Category:** pil_control / BC velocity (V3 obs)
- **Motivation:** Seed the pil_control anchor with the best v3_vs_v5 control recipe — the V3 (66D, no action history) arm, which the obs ablation found best for control.
- **Concrete config:** BC velocity, `pil_mode=True`, core MLP [512,256,128] + LIDAR attention; V3 66D obs (no action history); checkpoint (cluster) `<cluster>/.../v3_vs_v5/control_v3/bc_training_20260605_124617/checkpoints/best`. Action-history length is a free knob for batch-1+.
- **Expected outcome:** @0.04 = 95% (single-density, single-seed). Full 6-density composite pending a VPN re-eval.
- **Expected falsification:** if the 6-density re-eval composite lands < ~75, the @0.04 number overstated generalization.
```

- [ ] **Step 5: Write `pil_trajectory/batch_0/report.md`**

Create `autoresearch_round5/brainstormer/pil_trajectory/batch_0/report.md`:
```markdown
# Brainstormer Report — Stream `pil_trajectory`, Batch 0 (human-seeded)

## Slot 1
- **Category:** pil_trajectory / BC trajectory (V3 obs)
- **Motivation:** Seed the pil_trajectory anchor with the best v3_vs_v5 trajectory recipe — the V3 (66D) arm.
- **Concrete config:** BC trajectory, `policy_type="trajectory"`, horizon 10, `trajectory_scale=5.0`, core MLP [512,256,128] + LIDAR attention; V3 66D obs; checkpoint (cluster) `<cluster>/.../v3_vs_v5/trajectory_v3/bc_trajectory_training_20260606_154503/checkpoints/best`. Action-history length is a free knob for batch-1+.
- **Expected outcome:** @0.04 = 83% (single-density, single-seed). Full 6-density composite pending a VPN re-eval.
- **Expected falsification:** if the 6-density re-eval composite lands < ~60, the @0.04 number overstated generalization.
```

- [ ] **Step 6: Verify all 5 reports exist**

Run:
```bash
cd <home>/playground_test
ls autoresearch_round5/brainstormer/*/batch_0/report.md | wc -l
```
Expected: `5`.

- [ ] **Step 7: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/brainstormer/
git commit -m "R5: human-seeded batch-0 brainstormer reports (5 paradigm streams)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 7: Write the 5 batch-0 experiment cards

**Files:**
- Create: `autoresearch_round5/experiment_cards/{stream}/batch_0/B0.json` (5 files)

**Interfaces:**
- Consumes: anchor JSONs (Task 5) for part-5 numbers; brainstormer reports (Task 6) for parts 1–4.
- Produces: batch-0 cards the brainstormer globs as prior context.

- [ ] **Step 1: Generate cards from the report + anchor**

Run this generator (reads each anchor + report, writes the card with parts 1–5 filled, 6–7 null):
```bash
cd <home>/playground_test
python - <<'PY'
import json, os
streams = ["pure_rl","privileged_rl","offline_rl","pil_control","pil_trajectory"]
for s in streams:
    a = json.load(open(f"autoresearch_round5/state/anchors/{s}.json"))
    rpt = open(f"autoresearch_round5/brainstormer/{s}/batch_0/report.md").read()
    # crude slot-field extraction
    def field(name):
        for line in rpt.splitlines():
            if line.strip().startswith(f"- **{name}:**"):
                return line.split("**:",1)[1].strip()
        return f"TBD: report missing {name}"
    pd = a["per_density_success_rates"]
    table = " | ".join(f"{d}:{pd[d]['mean']:.1f}" for d in a["densities_present"])
    card = {
        "1_id_category": f"{s}-B0 — {field('Category')}",
        "2_motivation": field("Motivation"),
        "3_description": field("Concrete config"),
        "4_expected_result": field("Expected outcome"),
        "expected_falsification": field("Expected falsification"),
        "5_actual_result": (
            f"Composite {a['composite_mean']:.1f} "
            f"[{a['composite_ci_lower']:.1f},{a['composite_ci_upper']:.1f}] "
            f"(single_seed={a['single_seed']}, provisional={a['provisional']}, "
            f"densities_present={a['densities_present']}, obs_dim={a['obs_dim']}). "
            f"Per-density: {table}. Source checkpoint: {a['checkpoint']}. "
            f"Anchor: state/anchors/{s}.json."
        ),
        "6_analysis": None,
        "7_gap_and_future": None,
        "id": f"{s}-B0", "stream": s, "batch": 0,
        "status": "complete", "reopen_candidate": False,
        "source_path": a["checkpoint"],
        "build_commit": os.popen("git rev-parse HEAD").read().strip(),
    }
    d = f"autoresearch_round5/experiment_cards/{s}/batch_0"
    os.makedirs(d, exist_ok=True)
    json.dump(card, open(f"{d}/B0.json","w"), indent=2)
    print("wrote", f"{d}/B0.json")
PY
```
Expected: 5 `wrote ...` lines.

- [ ] **Step 2: Validate the cards (parts present; 6–7 null; id/batch correct)**

Run:
```bash
cd <home>/playground_test
python - <<'PY'
import json, glob
for f in sorted(glob.glob("autoresearch_round5/experiment_cards/*/batch_0/B0.json")):
    c = json.load(open(f))
    for p in ("1_id_category","2_motivation","3_description","4_expected_result","5_actual_result"):
        assert c[p] and not str(c[p]).startswith("TBD:"), f"{f} part {p} empty/TBD"
    assert c["6_analysis"] is None and c["7_gap_and_future"] is None
    assert c["batch"] == 0 and c["id"].endswith("-B0")
    print("OK", c["id"])
print("ALL CARDS VALID")
PY
```
Expected: 5 `OK {stream}-B0` + `ALL CARDS VALID`. If any part is `TBD:`, fix the report wording in Task 6 and re-run Step 1.

- [ ] **Step 3: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/experiment_cards/
git commit -m "R5: human-seeded batch-0 experiment cards (5 paradigm streams)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

### Task 8: Final consistency verification + VPN-queued TODO note

**Files:**
- Create: `autoresearch_round5/state/batch0_vpn_queue.md`

**Interfaces:**
- Consumes: all prior tasks.

- [ ] **Step 1: End-to-end consistency sweep**

Run:
```bash
cd <home>/playground_test
echo "== anchors =="; ls autoresearch_round5/state/anchors/*.json | wc -l   # expect 5
echo "== cards =="; ls autoresearch_round5/experiment_cards/*/batch_0/B0.json | wc -l  # expect 5
echo "== reports =="; ls autoresearch_round5/brainstormer/*/batch_0/report.md | wc -l  # expect 5
echo "== no stale no-batch0 claims =="; grep -nE "no inherited anchors|batch-1 establishes (its|round 5)" autoresearch_round5/program.md || echo CLEAN
echo "== no no-underscore experiment_cards dirs =="; grep -rnE "experiment_cards/\{stream\}/batch\{[0-9N]" autoresearch_round5/ || echo CLEAN
echo "== tool re-runnable (idempotent) =="; source activate.sh; python autoresearch_round5/tools/seed_batch0.py --write && git diff --quiet autoresearch_round5/state/anchors/ && echo "IDEMPOTENT (modulo created_at)" || echo "CHECK created_at only"
```
Expected: `5/5/5`, two `CLEAN`, and an idempotency note (only `created_at` may differ).

- [ ] **Step 2: Record the VPN-queued re-evals**

Create `autoresearch_round5/state/batch0_vpn_queue.md`:
```markdown
# Batch-0 anchors — VPN/GPU-queued upgrades

These anchors are seeded from existing metrics and are flagged
`provisional`/`single_seed`. When cluster access returns, run and then re-run
`python autoresearch_round5/tools/seed_batch0.py --write`:

- [ ] pure_rl: re-eval at density 0.12 (circle_radius=0.3) → 6/6 composite.
- [ ] privileged_rl: re-eval at density 0.12 (circle_radius=0.3) → 6/6 composite.
- [ ] pil_control: 6-density sweep of `control_v3` checkpoint (circle_radius=0.3) → replace @0.04-only anchor.
- [ ] pil_trajectory: 6-density sweep of `trajectory_v3` checkpoint (circle_radius=0.3) → replace @0.04-only anchor.
- [ ] (optional) offline_rl: retrain f21 to materialize a local checkpoint.
- [ ] (optional) 3-seed re-evals of the 4 single-seed streams for paper-grade CIs.

After each: update the corresponding `state/anchors/{stream}.json` source paths in
`seed_batch0.py` (point pure/priv to the new 6-density run; point PIL to the new sweep dir).
```

- [ ] **Step 3: Commit**

```bash
cd <home>/playground_test
git add autoresearch_round5/state/batch0_vpn_queue.md
git commit -m "R5: record VPN-queued batch-0 anchor upgrades (0.12 + PIL 6-density)

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"
```

---

## Self-Review Notes

- **Spec coverage:** §4.2 anchor mechanism → Tasks 2, 5; §4.3 sources → Task 4/5; §4.4 CI/flags → Task 4; §4.5 artifacts → Tasks 4–7; §4.6 program.md → Task 3; §4.7 analyzer guard → Task 2; §8.2 naming → Task 1; §8.1 action-history → Task 3 Step 5; §8.6 circle_radius → Task 4 source wiring (density subdir only) + Task 8. All covered.
- **Provisional/single_seed** flags computed in `build_anchor` and asserted in Task 5/7.
- **Type consistency:** `load_success_pct`, `composite`, `bootstrap_ci`, `build_anchor` names match across tool + tests.
- **VPN-blocked work** is excluded from execution and captured in Task 8 Step 2.
