# Summary so far — Stream `d09`, Batch 2

## Current state relevant to this stream

d09 is the anchorless paradigm-discovery stream (`card.anchor_reference = null`,
project.yaml `class: new`). There is no `state/anchors/d09.json`; the bar is the
card's `expected_falsification` clause, not a paradigm anchor (program.md §12.6).

**The de-facto benchmark to beat** is the strong OFF baseline that emerged in
d09-B1: a **LIDAR-Attention + 3-step action-history velocity student**
(immutable core MLP (512,256,128), V5 75D obs, train δ=0.04, pil_control eval
path). At single-seed it scored **composite 77.6** with a remarkably flat
density profile (89/88/87/80/71/69 % success across δ=0.01→0.16) — i.e. it
already holds **69 % at δ=0.16**. Any d09-B2 proposal is implicitly racing this
number (within seed noise — only single-seed exists, ~10pp band).

**B1 result and dominant failure mechanism** (from
`experiment_cards/d09/batch_1/B1.json` parts 5/6/7): B1 added an
**occluded-LIDAR-occupancy-completion predictive aux head** off the shared
frozen-core penultimate (λ=0.2 ON vs λ=0 OFF, capacity-matched, 330,372 params
both arms). Result **FALSIFIED, opposite sign**: composite ON=46.1 vs OFF=77.6
(Δ=−31.5), collision-dominated and monotone-worst in the OOD tail (ON collision
12→80 % across δ; OFF 8→31 %).

The mechanism (3-turn kkanbu-directed forensics, parts 6/7) was pressure-tested
and **revised away from the naive "blind action-history copycat" lead**: it is a
**control-gain reallocation / capacity-theft** effect in the shared trunk. The
occupancy aux *inflated* the LIDAR-encoder pathway (absolute gain ×3, trunk rank
×2, attention-weights rank ×9) while *starving* the goal-following pathway's
control gain (×0.21) and lowering overall control authority (×0.33). Crucially,
OFF avoids obstacles through a **high-gain committed goal-following circuit**,
NOT instantaneous LIDAR reactivity — so the aux stole gain from exactly the
circuit that does the avoidance work. Key decoupling: **perception fidelity and
avoidance behavior are independent** here — the aux genuinely learned occupancy
completion (BCE 0.69→0.41) yet the policy drove straight into obstacles.

## Relevant prior websearch (d09 batch 1)

From `websearches/d09/batch_1/report.md`: kkanbu committed B1 to "generative /
predictive obstacle-GEOMETRY auxiliary" and supplied the capacity-matched-ablation
discipline. Load-bearing carry-over citations still relevant to B2:
- **Ni et al. 2024, "When does Self-Prediction help?"** (arxiv 2406.17718) — a
  *formal* account of when self-prediction auxiliaries help vs hurt; directly
  speaks to why B1's aux backfired.
- **Fang et al. 2023** (2310.06089) — predictive aux carries generalization at
  *smaller* capacity (the capacity-disentangling precedent).
- GBlobs (2503.08639), ATPPNet (2401.17399) — local-geometry / temporal-LIDAR
  prediction templates (now de-prioritized given B1's negative result).

## Known open questions (entering B2)

The B1 card's own §7 names the natural follow-ups:
1. Is the failure **true capacity-theft** (any aux objective on a fixed-budget
   shared trunk necessarily robs control gain) or an **optimization-path
   artifact**? Resolving it needs **architectural pathway isolation**:
   stop-gradient between aux head and the control trunk, or a capacity-matched
   *parallel/separate* encoder branch for the aux.
2. Does a **goal-pathway-protecting** design (separate aux trunk; aux only on the
   LIDAR sub-encoder) recover any intended density-invariance while preserving
   the <1m swerve slope and goal-following gain?
3. Or pivot to a **distinct paradigm-discovery direction** that targets the
   *control circuit / committed-action* invariant the B1 forensics implicated,
   rather than the perceptual representation — since B1 showed the invariant we
   care about may live in control, not perception.

Whatever territory kkanbu commits to, the immutables hold: LIDAR-only, frozen
locomotion, core MLP (512,256,128) immutable (aux modules / separate branches
around the core are allowed per §12.8), V5 env, train δ=0.04 only, no curriculum.
