# Summary So Far — Brainstormer, Stream `d06`, Batch 1

> Hybrid stream, NO batch-0 card. Designs from paradigm priors, blind to siblings
> (all 11 streams run in parallel from t=0, ADR 0012 / program.md §4.2). Inputs:
> this batch's websearch + the 5 paradigm anchors (`state/anchors/*.json`) + §12/§13
> conventions.

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/d06/batch_1/report.md`.
- **Shared failure mode = OOD density collapse.** All five paradigms hold in-distribution
  (δ≤0.04, 92-99% success) but collapse out-of-distribution at δ=0.12-0.16 (62-73%).
  The websearch frames this as a property of the *task formulation* across loss surfaces
  (program.md §13.5), so the high-value move is to attack the formulation/perception, not
  sweep a method. Literature analog: density-domain generalization / single-source-as-
  multiple-density-domains (DDFE, 2312.12098).
- **Recipe A — offline→online**: IQL/CQL pretrain on `v5_clean.hdf5` (offline anchor 62.98)
  then online RL fine-tune (RLPD-style 50/50 replay + LayerNorm critic, annealed BC weight).
  Higher ceiling but **high infra risk** — online here is off-policy (SAC) vs the repo's PPO;
  no offline→online trainer is wired. Websearch flags trainer wire-up cost.
- **Recipe B (recommended, lower infra risk)** — build on the **strongest anchor
  (privileged_rl, 85.83)** plus a **density-invariant perception aux module** (PointNet
  set-encoder / circular CNN) around the immutable core MLP (legal per §12.8), optionally
  an aux occupancy/collision-risk prediction head (SCOPE). Permutation-invariant set
  encoders are density-invariant *by construction* — a mechanistic OOD bet rather than a
  tuning gamble.
- Cheap orthogonal knob noted but not central: LIDAR input dropout/jitter (perturbs
  perception, not the fixed obstacle field; safety caveat — pair with collision penalty).

## 2. Project conventions for this stream
d06 is `class: hybrid, specificity: combination_or_improvement` (project.yaml). Verbatim
anchors that bind this slot:
- program.md §12.6: "**d06–d07**: combination / improvement of the paradigm streams.
  Cross-paradigm hybrids (e.g., offline→online), architectural extensions on top of a
  paradigm result, or transfer of a paradigm mechanism to another paradigm... batch-1
  designs from paradigm *priors* (blind to siblings); batches 2–4 fold in whatever sibling
  results have completed."
- program.md §12.8: "**PointNet** (set view): permutation-invariant; **density-invariant by
  construction**." and "Specifying a non-default LIDAR architecture is an available design
  decision in any stream's slot proposal (assuming it doesn't violate the core-MLP
  immutability — auxiliary perception heads around the core are free)."
- program.md §5 (immutable): "**Network hidden sizes for the core policy MLP**: `(512, 256,
  128)`. Non-negotiable. Auxiliary modules around the core MLP may have their own
  dimensionalities — those are free."
- program.md §13.5: "If all paradigms converge to roughly the same OOD ceiling, that ceiling
  is a property of the task formulation — and finding it (then **breaking it by changing the
  formulation rather than the method**) is one of the highest-value possible Round 5 outcomes."
- program.md §12.2 (privileged_rl, the base paradigm): "**Asymmetric actor-critic**: critic
  sees `privileged_state`... actor sees LIDAR + state only... the `strategy=\"privileged_rl\"`
  switch in `go1_navigation_forest_env_v5.py`... the standard PPO trainer wires the critic to
  read it."

## 3. Within-stream prior cards (R5)
None. d06 has no batch-0 card and no anchor JSON (`experiment_cards/d06/` empty;
`state/anchors/d06.json` absent). This is batch-1 of a from-priors hybrid stream.

## 4. Cross-stream R5 cards relevant to this stream
None. No cards exist in any stream yet (all parallel from t=0; `grep -rl d06
experiment_cards/` returns nothing). Design is blind to siblings by construction (§12.6).
The only cross-stream inputs are the 5 paradigm **anchors** (all present, all
`provisional:false`, none abandoned — `state/streams/` is empty):
- privileged_rl **85.83** (single-seed) — per-density 0.01-0.16: 99/100/99/91/89/64
- pure_rl **83.00** (single-seed) — 100/100/96/87/69/73
- pil_control **78.72** (single-seed) — 99/98/92/83/70/62
- pil_trajectory **63.39** (single-seed) — 98/94/77/62/48/45
- offline_rl **62.98** (3-seed, CI [60.4,65.9]) — 99/98/93/67/45/35

## 5. Reopen candidates in this stream
None (no prior batches in this stream).

## 6. What is UNKNOWN
The decisive open questions this slot should address:
1. **Is OOD collapse a perception-representation artifact, or an irreducible task ceiling?**
   Every paradigm flattens the 64 LIDAR beams into a fixed vector and feeds the core MLP. A
   policy trained at δ=0.04 sees a *characteristic flat-vector statistic* (few short returns);
   at δ=0.16 the vector's statistics shift out of the training manifold. A **permutation-
   invariant set encoder** (PointNet: per-beam shared MLP → symmetric max-pool) is invariant
   to *how many* beams return obstacles, so the encoded feature should drift less across
   densities. UNKNOWN: does swapping the actor's perception to a set encoder measurably lift
   the high-weight OOD cells (δ=0.12 w=2.0, δ=0.16 w=2.5) over the privileged_rl anchor?
2. **Does the density-invariant architecture compose with the strongest paradigm
   (privileged_rl)?** privileged_rl already wins (85.83) via an asymmetric privileged critic.
   UNKNOWN: stacking the density-invariant actor perception ON the privileged-critic training
   signal — does the combination beat the privileged_rl anchor, or does the privileged critic
   already saturate the gain a better actor encoder could provide?
3. **Infra-risk tradeoff.** Offline→online (recipe A) has a higher ceiling but no wired
   trainer (PPO vs off-policy SAC). For a single batch-1 with the 1+2 seed protocol, is the
   lower-risk architecture bet (recipe B) the better first probe? (Answer used in design: yes
   — recipe A is a candidate for a later d06/d07 batch once infra exists.)
