# Summary so far — Stream `d06`, Batch 1

## Current state relevant to this stream

`d06` is a **hybrid** stream (`class: hybrid`, `specificity: combination_or_improvement`
in `project.yaml`). Per program.md §12.6 and §4.2, hybrids design **cross-paradigm
combinations / improvements**: offline→online, architectural extensions on top of a
paradigm result, or transfer of a paradigm mechanism into another paradigm. It has
**no batch-0** and **no `state/anchors/d06.json`** (confirmed: `experiment_cards/d06/`
is empty; only the five paradigm anchors exist). At t=0 no sibling results from this
round are complete, so batch-1 designs **from paradigm priors** — the §12 paradigm
definitions and known mechanisms, NOT this round's numbers (§4.2). The brainstormer
will set `card.anchor_reference` to 1–2 paradigm stream names; the threshold is
`max(referenced anchor means)` over non-provisional, non-abandoned references (§4.5).

**Paradigm priors (qualitative, from `state/anchors/*.json` + §12, not a target to hardcode):**
the five paradigm batch-0 anchors are non-provisional and 6-density (offline_rl is
multi-seed, the rest single-seed). Rough ordering: privileged_rl ≳ pure_rl are
strongest; pil_control sits below; offline_rl and pil_trajectory are weakest. A hybrid
that beats `max(referenced means)` must clear the stronger of its two referenced
paradigms — referencing a strong paradigm sets a high bar.

**Known per-paradigm failure mechanisms (from §12), the levers a hybrid can attack:**
- **offline_rl** (§12.3): expert-only success-filtered demos cap what value-aware
  policies learn beyond BC; §12.3 explicitly suggests **hybrid offline→online** or
  data-augmentation when pure offline plateaus. Action space is 3D velocity for all
  offline algos (IQL/CQL); no waypoint actor exists.
- **pil_trajectory** (§12.5): waypoint BC currently **underperforms velocity** (~0%
  at high density) despite theoretical advantages — an open problem, not a property.
- **pil_control** (§12.4): velocity BC; `vy=0` expert artifact historically causes
  circuitous arcs.
- **privileged_rl** (§12.2): asymmetric actor-critic OR privileged-obs→LIDAR
  distillation; the teacher→student gap is the transferable mechanism.
- **pure_rl** (§12.1): symmetric-critic PPO; reward shaping + action-history are knobs.

The cross-cutting metric is **density OOD generalization** (§2): δ=0.04 train, six-density
weighted composite with OOD densities (δ>0.04) up-weighted (weights 1→2.5, divisor 9.0).

## Relevant prior websearch reports

None. This is batch 1 of `d06`; there is no `websearches/d06/batch_0/`. No prior
d06 websearch findings to fold in.

## Known open questions

- Which **single cross-paradigm transfer** most plausibly improves OOD-density
  survival under a LIDAR-only, frozen-locomotion, fixed-δ=0.04-training constraint?
- Does **offline→online fine-tuning** (warm-start RL from an offline/BC policy)
  recover the OOD survival that pure-offline plateaus on, without curriculum
  (curriculum is disallowed, §5)?
- Can a **privileged teacher mechanism** (asymmetric critic or privileged-obs
  distillation) be transplanted onto a different paradigm (e.g. teacher-guided
  offline RL, or DAgger-style relabeling of BC) to harden OOD density?
- Is there an **architectural extension** (auxiliary perception head around the
  immutable [512,256,128] core — §12.8: circular CNN, PointNet, attention) that
  transfers density-invariance across paradigms?
