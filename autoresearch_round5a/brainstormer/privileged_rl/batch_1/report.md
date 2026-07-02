# Brainstormer Report — Stream `privileged_rl`, Batch 1

**Stream**: privileged_rl
**Batch**: 1
**Total iterations**: 2 (one consult, 3 kkanbu turns on one reused session; turn-1 proposal + 2 neutral falsification-completion turns)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none existed)

> **Re-fire note**: a prior dispatch of this slot recorded `kkanbu UNREACHABLE` (MCP tools
> not registered in that invocation). This invocation reached kkanbu successfully
> (profile `scientist` active, `learn=False`, single reused session_id
> 91e4d65f-d0b5-46b6-a8d3-e25cbdac8195). The stale unreachable report.md/iteration_1.md
> have been overwritten with the real consult.

## Slot
- **Category**: critic-enrichment / asymmetric-AC (nearest-k clearance added to `privileged_state`)
- **Motivation** (kkanbu, verbatim): "the cleanest possible experiment to actually answer the live mechanistic question, not just nudge a number. The whole δ=0.16 cliff is the only thing here worth caring about ... the deep unknown is diagnostic: is the actor's tight-gap failure a critic value-estimation gap, or an irreducible LIDAR-perception gap? Critic enrichment is the one lever that isolates that, because it touches *only* the critic — the actor stays LIDAR-only, the MLP and locomotion stay frozen, the env already carries the obstacle geometry privileged-side, so it's the cheapest, lowest-risk, and most attributable single-axis mutation against the real B0 recipe. If enriching the critic alone moves δ=0.16, the failure was partially observable and value-estimation-bound; if it does nothing, I've learned the gap is irreducibly in the actor's perception — and that's a real, mechanistically interpretable result either way."
- **Concrete config** (kkanbu, verbatim): "Start from the REAL B0 recipe verbatim — entropy_cost=0.0112, lr=0.0005, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8, restore-continuation from the same 000125798400 checkpoint, k=3 (anchor's k, unchanged). The ONE mutation: env-side, append nearest-k signed clearance distances to privileged_state — privileged_state = concat([combined_state, normalized_waypoints, nearest_k_clearance]). I'd pick k=3 nearest obstacles, signed gap-to-nearest-surface (negative inside the inflation radius), computed from the obstacle_positions/shape_info the env already exposes — no new perception, no actor change, no reward change. Critic MLP input dim grows by k=3; everything else identical. I choose signed clearance over a radius-density count because it's the most directly informative feature at tight gaps — it tells the critic exactly how close to collision the state is, which is precisely the δ=0.16 regime."
- **Expected outcome** (kkanbu, verbatim): "δ=0.16 is the only cell with headroom (64% at weight 2.5). If the actor's blind spot is partially observable from privileged clearance, I'd expect δ=0.16 to lift meaningfully — call it +8 points or more (64→≥72) — with δ≤0.12 holding at 89-100% since the critic change can't distort the near-saturated easy cells ... Composite should move from 85.83 by at least ~+1.5 given the 2.5 weight on δ=0.16. I'm honestly not certain it will move at all — that's the point of running it."
- **Expected falsification** (kkanbu, verbatim, iteration_2 turn-2b): "Hypothesis — that enriching the privileged critic with nearest-k (k=3) signed clearance distances sharpens its value estimates at the hardest densities and thereby tightens the LIDAR-only actor's policy gradient where the cliff bites — about stream privileged_rl is FALSIFIED if the δ=0.16 OOD success rate does not rise from the ~64% baseline to ≥72% (i.e. a +8-point move at the worst density), AND the composite_weighted does not improve by at least +1.5 over the 85.83 anchor." Primary metric = δ=0.16 worst-density success; composite = secondary guard; falsification holds against the 1+2 confirmation seeds (must survive seeds 2+3, not a noisy single-seed +8).
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only: clearance added to `privileged_state` is critic-side only; actor stays LIDAR+state — OK. (2) Locomotion frozen: navigation restore-continuation only, no loco gradients — OK. (3) Env fundamentals fixed: clearance derived from existing obstacle geometry; physics/30×30 room/obstacle-gen unchanged — OK. (4) Eval pipeline fixed: six-density sweep + composite weighting untouched, training-side change only — OK. (5) Training-data scale fixed: RL, num_timesteps=5e8 unchanged, no 10× — OK. (6) Core MLP (512,256,128) immutable: hidden sizes untouched; critic *input* dim grows by 3 (auxiliary input expansion via the §12.2-documented `privileged_state` mechanism) — OK. (7) Env = V5: same `Go1NavigationForestEnvV5`, env-side mutation within V5's privileged_state assembly — OK. (8) No curriculum: fixed δ=0.04, no density/reward/goal schedule, k=3 fixed, clearance is a constant feature def not a schedule — OK.
- **Anchor reference**: null (paradigm stream — ADR 0009: paradigm streams carry no anchor_reference; the bar is this stream's own anchor 85.83 / the δ=0.16 cell).
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal) + [iteration_2.md](iteration_2.md) (falsification completion)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | critic-enrichment / asymmetric-AC | Append nearest-k=3 signed clearance to `privileged_state` (critic-only), all else = REAL B0 recipe; aim δ=0.16 64→≥72, composite +≥1.5 vs 85.83 | filled |
