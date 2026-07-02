# Brainstormer Report — Stream `pure_rl`, Batch 1

**Stream**: pure_rl
**Batch**: 1
**Total iterations**: 4
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none existed in this stream)

> **Re-fire note.** A prior dispatch recorded kkanbu UNREACHABLE (MCP not
> attached to that invocation) and skipped the slot. This re-fire reused
> `summary_so_far.md` verbatim; kkanbu is now reachable (profile `scientist`,
> per project.yaml / ADR 0014, verified via `kkanbu_of_who`). The slot is now
> FILLED. All four `kkanbu_answer` calls passed `learn=False` and reused one
> session_id (`8b91e813-f3f0-41d6-a1d8-827a37f74bf2`).

## Slot
- **Category**: entropy-regularization (raise `entropy_cost`, single-axis)
- **Motivation** (kkanbu, verbatim): "I have to respect the no-curriculum
  immutable, which kills the cleanest version of the invariance family ... So for
  THIS single-axis slot, I want the lever whose mechanism is most isolable and
  most defensibly curriculum-free. Raising entropy_cost is an optimization-side
  schedule — explicitly permitted by immutable 8 — and it's a true one-knob A/B.
  The B0 entropy_cost=0.000172 is conspicuously low, and the field consensus
  (1904.08129) is that the PPO train-test generalization gap widens precisely
  when entropy regularization is starved. A policy that collapses to a
  near-deterministic mode trained at δ=0.04 will be brittle exactly where the
  action distribution needed to be wider — the denser fields ... That's the OOD
  survivor population I need to lift. ... coarse-and-isolable beats
  sharp-and-confounded when the whole point is a clean mechanistic attribution."
- **Concrete config** (kkanbu, verbatim): "rl_config.entropy_cost: 0.000172 →
  0.001 (roughly a 6× raise ...). EVERYTHING else held at B0 — learning_rate
  0.000846, discounting 0.9908, gae_lambda 0.9359, batch_size 10240,
  unroll_length 20, num_timesteps 5e8, same restore_checkpoint_path, k,
  architecture, reward weights, training δ=0.04. Single-axis: one field,
  entropy_cost." (Mutates the ACTUAL B0 optuna+restore recipe, not literal
  config-file defaults — attribution discipline satisfied; 1+2 seed staging
  applies.)
- **Expected outcome** (kkanbu, verbatim): "I expect the lift to concentrate in
  the OOD tail δ∈{0.08,0.12,0.16}, where B0 sits at 87/69/73, not in the
  saturated δ∈{0.02,0.04,0.06} (100/100/96). Mechanistically: more entropy →
  less mode-collapse onto the δ=0.04 obstacle statistics → a wider, less overfit
  action distribution that survives denser configurations. Given the composite
  weights 1.5/2.0/2.5 there, even a modest +5–8 success at δ=0.12 and δ=0.16
  should move the weighted composite from 83.0 to roughly 85–87. I'd call ~+2
  composite or better ... genuinely interesting."
- **Expected falsification** (kkanbu, verbatim, iter 4 — realigned to this
  proposal): "Hypothesis H about stream pure_rl — that raising
  rl_config.entropy_cost from 0.000172 → 0.001 (everything else held at B0)
  induces a more density-invariant circuit by broadening exploration at the fixed
  training density — is FALSIFIED if the OOD-concentrated composite over
  δ∈{0.08,0.12,0.16} does not improve by at least +2 points versus the 83.0
  pure_rl anchor."
  (kkanbu's standing qualifier, iter 2–3: its real falsifier is explanatory —
  "whether I can explain the gain as invariance rather than memorized union of
  densities" — and "a bare +2 doesn't move me ... coverage masquerading as
  generalization"; the +2 is the schema-required numeric line it agreed to honor.)
- **Immutables self-check**: pass — all 8 §5 immutables respected.
  1. LIDAR only — config changes only `entropy_cost`; obs stays V5 75D (2 base +
     64 LIDAR + 9 action history), no camera/depth/RGB — OK.
  2. Locomotion frozen — PPO trains only the nav policy; the joint-controller
     checkpoint is untouched, no gradients into it — OK.
  3. Environment fundamentals fixed — physics, 30×30 m room, obstacle-generation
     logic all unchanged; only `entropy_cost` moves — OK.
  4. Evaluation pipeline fixed — scored on the unchanged six-density sweep with
     the fixed composite weighting; only target density varies — OK.
  5. Training-data scale fixed — on-policy PPO, same restore-continuation
     checkpoint and num_timesteps=5e8; no demo/data scale-up — OK.
  6. Core MLP (512,256,128) immutable — policy/value architecture held at B0 — OK.
  7. Env = Go1NavigationForestEnvV5 — env unchanged — OK.
  8. No curriculum — `entropy_cost` is the entropy/exploration coefficient, which
     immutable 8 explicitly lists as NOT curriculum ("exploration noise / entropy
     coefficient ... are permitted"); training δ stays fixed at 0.04 with no
     density/room/obstacle/reward/goal schedule across steps — OK.
- **Anchor reference**: `null` (pure_rl is a paradigm stream — ADR 0009 policy).
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal);
  [iteration_4.md](iteration_4.md) (aligned falsification clause).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | entropy-regularization | Single-axis raise `rl_config.entropy_cost` 0.000172 → 0.001 (all else held at B0) to lift OOD survivors δ∈{0.08,0.12,0.16} above the 83.0 anchor | filled |
