# Summary so far — Stream `d11`, Batch 2

## Current state relevant to this stream

`d11` is a **tuning stream** (program.md §12.7): batch-1 tunes an assigned baseline
paradigm with a single knob; later batches **re-target the current cross-stream
champion**. There is no `state/anchors/d11.json` — a tuning stream benchmarks against
the recipe it re-targets, not a fixed paradigm anchor.

**d11-B1 result (3-seed COMPLETE, FALSIFIED).** B1 was a single-knob A/B on the
`privileged_rl-B0` recipe: discounting `0.9951 → 0.985` (effective horizon ~204 → ~67
steps), hypothesis that the δ=0.16 cliff is over-long-horizon myopia. 3-seed composite
**65.48 ± 14.22**, Δ vs `privileged_rl-B0` anchor (85.83) = **−20.35 pp**, entire CI
below anchor (`experiment_cards/d11/batch_1/B1.json` part 5). δ=0.16 mean fell 64 → 50
(per-seed 38/58/54, no seed ≥69). Falsification clause **triggered, robust at 3-seed**:
horizon-shortening is a dead end. The single-seed −38.55 crater was a checkpoint-selection
artifact (EMA `best_step=0` → fall-back-to-latest selected seed_1's most-degraded ckpt).

**Revised dominant failure mechanism (B1 parts 6–7).** At comparable (peak) policy
quality, γ=0.985 reaches far goals fine (δ=0.01 success 98–100%, timeout ~0). The
residual δ=0.16 harm is **collision / CLUTTER-COMMITMENT on the final approach**:
peak-seed collisions get to within median 4.6–8.1 m of the goal — 90–98% inside the
empty-board capture radius — then crash on the last band of clutter, with timeout ~0.
This is *not* value-reach myopia; it is reactive braking commitment. B1 explicitly notes
this **converges with `d10-B1` and `d07`** independently: the invariant δ=0.16 failure is
a closing-speed / clutter channel, not the value horizon.

**Current cross-stream champion (re-target this per §12.7).** `d07-B1 armA` =
raw-LIDAR-student **DAgger distillation** (privileged-obs teacher → LIDAR-only student,
on-policy queries at fixed δ=0.04), composite **87.28 ± 0.56**, CI-clean above the
strongest anchor `privileged_rl-B0` (85.83). It cracks the OOD tail: δ=0.16 success
**74.3** vs anchor's ~64 (+9), δ=0.12 = 86.0 (`experiment_cards/d07/batch_1/B1.json`
part 5). The other δ=0.16-cracker is `privileged_rl-B1` critic-only clearance (+9 @
δ=0.16 via the value signal). d07's open question (part 7): is armA's DAgger circuit
*already* the density-invariant circuit, or a memorized union of δ=0.04 patterns?

## Relevant prior websearch reports

`websearches/d11/batch_1/report.md` searched PPO regularization (entropy coeff, L2,
LR-warmup/flat-minima) for the then-target `pure_rl`. Those findings are **not directly
relevant** to a B2 that re-targets the DAgger champion — except the general theme that
better optimization *signal/regularization*, not structural levers, drives OOD
robustness. WebFetch was unavailable that run (context-mode redirect); same expected here.

## De-confliction (load-bearing)

WARNING: `d10-B2` is **already running an inverse-TTC closing-speed-penalty reward** on the
pure_rl recipe (`experiment_cards/d10/batch_2/B2.json`: `-k*closing_speed*1[min_beam_range
< d_gate]`, single scalar k swept, `reviewed_pass`). B1's part-7 "soft inverse-TTC braking
reward" suggestion **collides** with d10-B2. **d11-B2 must pick a DISTINCT lever** — the
natural move is a single-knob tune on the **DAgger distillation recipe** (champion):
e.g. a DAgger schedule/query knob (beta mixing, query frequency), teacher-blend coefficient,
or a value/advantage-shaping knob exploiting the `privileged_rl` critic-clearance finding.
Thesis: better *learning signal* (DAgger, critic-clearance) fixes δ=0.16, not structural
braking levers.

## Known open questions

- For DAgger distillation specifically: which single hyperparameter most affects OOD-tail
  (δ=0.16) generalization without regressing the easy low-density bands — the DAgger beta
  mixing schedule, query/aggregation frequency, teacher-action blend, or a value-aware
  weighting of aggregated states?
- Is there a literature-grounded DAgger single-knob that targets *coverage of hard
  on-policy states* (the clutter the student visits) without a new loss term — staying
  legal under §5 (no new losses/paradigms/architectures) and §12.7 (single-knob tuning)?
- Does a critic/advantage-weighted DAgger (weighting aggregated states by teacher value
  or disagreement) exist as a single-coefficient knob, distinct from a reward term?

## Immutables (govern every B2 edit)

LIDAR-only perception, frozen locomotion, core MLP (512,256,128), V5 env, train δ=0.04
only, no curriculum. Single-knob (tuning stream). DAgger teacher = `privileged_rl-B0` ckpt.
