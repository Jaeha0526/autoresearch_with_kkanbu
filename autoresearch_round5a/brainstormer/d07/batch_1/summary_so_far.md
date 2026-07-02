# Summary So Far — Brainstormer, Stream `d07`, Batch 1

Stream `d07` is a **hybrid** stream (`class: hybrid`, `specificity: combination_or_improvement`,
per `project.yaml streams`). It has **no batch-0** card and **no prior batches** — batch-1
designs from **paradigm priors only** (blind to sibling derived streams), per program.md §12.6.

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d07/batch_1/report.md` (4 WebSearch calls, kkanbu closed on ENOUGH at turn 2).
- **Mechanism frame**: the privileged_rl OOD cliff and offline_rl collapse share one shape — "a train-time crutch buys in-distribution competence, not density-invariance." Asymmetric-AC theory (arXiv 2509.26000) decomposes this: the privileged critic kills the *critic's* aliasing term but leaves the LIDAR-only *actor* free to memorize training density. (websearch report "For the brainstormer" + Turn 1 term 1.)
- **On-policy correction**: DAgger / RND-DAgger (targeted novel-state queries) / DART (noise-injected demo coverage) attack the compounding covariate shift that drives a distilled student into hard-to-recover OOD states. (Turn 1 term 2: arXiv 2411.01894v1, BAIR DART, 2506.16685.)
- **Distillation template**: privileged-obs TEACHER → degraded/LIDAR-only STUDENT distillation is the canonical robust-legged-nav recipe; aux implicit-obstacle representations harden against OOD map noise. (Turn 1 term 3: arXiv 2310.03581, 2308.12845.)
- **Invariance-inducing lever (the only one kkanbu grounded specifically)**: an APRL-style aux perception head — a density-invariant LIDAR encoding (distance-sorted KNN obstacle slots + bounded summary scalars, arXiv 2603.06729) — decorrelates features from training density *by construction*, not by query coverage. (Turn 2 term 4.)
- **Central test kkanbu insists on**: **coverage ≠ invariance** ("Chollet worry"). Beating the OOD tail is NOT sufficient — d07 must distinguish a genuinely density-invariant LIDAR circuit from a memorized *union* of densities the on-policy queries happened to cover. The recommended design holds query-density coverage fixed while toggling the invariance head.

## 2. Project conventions for this stream (program.md §12.6 — verbatim)
> **d06–d07**: combination / improvement of the paradigm streams.
> Cross-paradigm hybrids (e.g., offline→online), architectural extensions on
> top of a paradigm result, or transfer of a paradigm mechanism to another
> paradigm. Kkanbu picks freely. Because streams run in parallel (§4.2),
> batch-1 designs from paradigm *priors* (blind to siblings); batches 2–4
> fold in whatever sibling results have completed.

Anchor-reference policy for d06/d07 (program.md §4.5, ADR 0009): `anchor_reference` is a
list of **1–2 paradigm stream names**; threshold = `max(referenced anchor means)` over
**non-provisional, non-abandoned** references; anchorless (falsification clause) if none remain.

Architecture conventions (§12.8, verbatim, relevant to the aux-head lever):
> Specifying a non-default LIDAR architecture is a kkanbu-available design
> decision in any stream's slot proposal (assuming it doesn't violate the
> core-MLP immutability — auxiliary perception heads around the core are free).
> **PointNet** (set view): permutation-invariant; density-invariant by construction.

## 3. Within-stream prior cards (R5)
None. `experiment_cards/d07/` is empty; d07 has no batch-0 and no `state/anchors/d07.json`
(derived streams have no anchor JSON of their own — §4.5). Batch-1 designs from paradigm priors.

## 4. Cross-stream R5 cards relevant to this stream
No completed cross-stream cards with a part-7 referencing d07 exist yet (the 5 paradigm
streams have only batch-0 *anchors*, not batch cards with gap/future sections, at this point).
Available paradigm **anchors** (all from `state/anchors/*.json`, all `provisional:false`):

| Stream | composite_weighted | seeds | note |
|---|---|---|---|
| privileged_rl | 85.83 | single (2024) | teacher's paradigm; the sharp-cliff case the hybrid targets (0.16 success drops to 64%) |
| pure_rl | 83.00 | single (2024) | — |
| pil_control | 78.72 | single (2024) | BC-distillation paradigm |
| offline_rl | 62.98 | 3-seed (1,7,42) | only 3-seed anchor; weaker/different mechanism |
| pil_trajectory | 63.39 | single (2024) | — |

No abandoned streams (`state/streams/` empty). All 5 anchors are numerically usable.

## 5. Reopen candidates in this stream
None (no prior d07 batch).

## 6. What is UNKNOWN
The open questions kkanbu's proposal should address:
- **Does on-policy correction + an invariance head close the privileged_rl OOD cliff** (0.16
  success 64% → ?) for a LIDAR-only student, *and* is the gain attributable to **invariance**
  rather than mere **query coverage** of the OOD densities?
- **Which single axis** is the slot: teacher-side (asymmetric privileged critic vs privileged-obs
  BC teacher), correction-side (DAgger vs RND-DAgger vs DART), or aux-head-side (density-invariant
  LIDAR encoding). Keep it single-axis and runnable (team-lead directive).
- **The coverage≠invariance ablation**: what is the concrete control that holds query-density
  coverage fixed while toggling the invariance mechanism, so the result distinguishes the two?
- **anchor_reference**: 1 or 2 of {privileged_rl, pil_control, …}; which, and the implied bar
  (`max` of referenced means ≈ 85.83 if privileged_rl included).
- **Falsification clause**: the metric M and Δ that would FALSIFY the density-invariance hypothesis.
- Immutables: LIDAR-only student, frozen loco, core MLP (512,256,128), env V5, δ=0.04 fixed
  (teacher/correction/aux-head are training-side and aux-module-side — all permitted).
