# Summary so far — Stream `d07`, Batch 1

`d07` is a **hybrid** stream (cross-paradigm combination / improvement), with
**no batch-0**. Per program.md §4.2 and §12.6, batch-1 designs from paradigm
**priors** — blind to sibling streams' in-round results — pursuing a
cross-paradigm combination that improves **density OOD generalization**. The
brainstormer will set `anchor_reference` to 1–2 paradigm streams (§4.5), scored
against `max(referenced anchor means)`. Team-lead directive: d07 must pursue a
**different** hybrid angle than `d06`.

## Current state relevant to this stream

There is no `state/anchors/d07.json` (derived streams have none; §4.5). The
candidate reference benchmarks are the five paradigm anchors (all
**non-provisional**, so numerically usable). Composite-weighted (per §2,
weighted, central tendency = mean; ADR 0003) from `state/anchors/*.json`:

| stream | composite | d=0.04 | d=0.12 | d=0.16 | seeds |
|---|---|---|---|---|---|
| `privileged_rl` | 85.83 | 99 | 89 | **64** | 1 (single) |
| `pure_rl` | 83.00 | 96 | 69 | 73 | 1 (single) |
| `pil_control` | 78.72 | 92 | 70 | 62 | 1 (single) |
| `pil_trajectory` | 63.39 | 77 | 48 | 45 | 1 (single) |
| `offline_rl` | 62.98 (CI 60.4-65.9) | 93 | 45 | 35 | 3 |

(Source: `state/anchors/{stream}.json`.) Note: only `offline_rl` is 3-seed with
a real CI; the other four are single-seed B0 anchors — any d07 claim inside a
single-seed anchor's neighborhood is within seed noise, not signal (§2 +/-0.3 pp
determinism floor; multi-seed required for a real claim).

## Dominant failure mechanism (shared across paradigms)

Every paradigm anchor shows the **same OOD-density collapse**: near-perfect at
d<=0.04, monotone decay into the heavily-weighted d in {0.12,0.16} tail. Two
distinct failure shapes the literature can speak to:
- **Sharp high-density cliff** — `privileged_rl` (89->64 from 0.12->0.16) and
  `offline_rl` (steep 93->45->35). Value-aware / privileged policies fit ID
  tightly but fall off a cliff at the densest OOD.
- **Gradual erosion** — `pure_rl` / `pil_control` degrade smoothly, suggesting
  reactive LIDAR-only policies lose margin rather than catastrophically fail.

`pil_trajectory` is weak even ID (d=0.04 only 77%) — program.md §12.5 known
issue (waypoint mode underperforms velocity).

## Known open questions for a d07 hybrid

- Can a hybrid **transfer privileged_rl's ID strength + dense-density robustness**
  to a LIDAR-only deployable policy without the 0.16 cliff?
- Does **offline->online** (warmstart offline value/policy, then on-policy
  finetune) close offline_rl's OOD collapse — or does d06 likely claim that
  canonical example, pushing d07 to a distinct combination (e.g.
  privileged-critic-regularized PIL, BC-pretrain->RL-finetune, value-aware
  distillation, ensemble/disagreement-gated control)?
- Which cross-paradigm mechanism most directly targets the **OOD gap** (§13.1's
  one question) rather than ID score?

## Prior websearch reports (this stream)

None — d07 batch-1 is the first websearch for this stream. No
`websearches/d07/batch_0/` exists.
