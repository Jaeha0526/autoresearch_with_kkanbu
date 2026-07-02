# Summary So Far — Stream `d06`, Batch 2

## Current state relevant to this stream

d06 has one completed card, **d06-B1** (`experiment_cards/d06/batch_1/B1.json`,
status: complete, CORRECTED 3-seed). It ran a 2x2 dissection: {set-invariant
PointNet LIDAR head vs fixed-vector MLP} x {single-density δ=0.04 vs offline→online
re-weighting} around the frozen `(512,256,128)` core, asking whether
density-invariance is **architecture-carried** or **training-scheme-carried**.

There is **no d06 paradigm anchor** (`state/anchors/d06.json` absent — d06 is a
hybrid stream; B1 benchmarked against the pure_rl path anchor 82.99 and offline_rl
62.98). Round champion is **d07-B1 / d11-B2 ≈ 87.28–87.96** (`index.md`), which is
the de-facto bar a d06 improvement must approach.

**B1 corrected result** (`B1.json` part 5): after fixing an eval-scaling bug
(PointNet velocity head was wrongly routed through the MLP `tanh*0.75+0.75`
transform; pass-through fix recovered +17 pp), the set-invariant head scored
**71.59 ± 0.92** composite vs fixed_vector **79.20 ± 1.47** — a **MODERATE**
falsification (paired diff +7.61, CI excludes 0). Crucially the deficit is NOT
monotone: the arms are statistically indistinguishable at δ0.01/0.02/0.08, mild at
δ0.04/0.12, and the gap **concentrates almost entirely in the extreme OOD tail
δ0.16** (−17.33, CI [−23,−10]). OOD-tail sub-composite: set 60.39 vs fixed 70.42
(−10.03). So the PointNet set head buys NO OOD advantage and is mildly worse.

**Dominant failure mechanism** (`B1.json` part 6/7): a
**cardinality-disambiguation failure**. The symmetric max+mean pool preserves the
minimum-range VALUE but **discards WHICH bearing it came from**. Under
multi-obstacle clutter (high δ) the policy can't resolve which way to turn → it
stays collision-dominated and never times out, colliding more at δ0.16. The
matched-state counterfactual confirmed the alignment deficit survives
state-matching and concentrates in the multi-obstacle bucket — a true control
deficit, not coverage or selection. A residual caveat: eval vx (1.75–1.88) still
exceeds the demo-state ceiling (~1.25), so an OOD raw-saturation/vyaw-coupling
component may sit on top of the bearing-loss at δ0.16.

**B1 part-7 lever for batch 2**: the next move is a **bearing-PRESERVING,
permutation-respecting head** (attention / soft-argmin / direction-aware pool) —
it must beat fixed on the OOD tail by **≥+3** without giving back the mid-density
bands. kkanbu (scientist) also flagged the deeper axis: the cheapest reliable route
to the invariant circuit may live in the **TRAINING SCHEME, not the architecture** —
B1 is direct evidence an architectural inductive bias did NOT carry density-invariance
and actively hurt. So a confirming bearing-preserving control AND a scheme-side
attack on the SAME fixed-order head are both on the table.

## Relevant prior websearch report (batch 1)

`websearches/d06/batch_1/report.md` anchored d06 on the auxiliary-perception-head
lever (PRIMARY) + offline_rl (SECONDARY), and warned that PointNet permutation/
cardinality invariance is structural but a plain symmetric pool can be brittle.
Note: WebFetch was **unavailable** in that run (ctx_* tools unregistered); findings
rested on WebSearch snippets. Cited self-attention/Set-Transformer and Attentional
PointNet as cardinality-invariant operators, and offline→online balanced-replay
discipline. Batch 2 should test whether deep-fetch is now reachable.

## Known open questions

- Is the residual δ0.16 deficit a **true architectural OOD-tail weakness** (lost
  bearing) or the leftover **raw-saturation/vyaw caveat** (eval vx > demo ceiling)?
- Does a **bearing-preserving** encoder (attention pooling / soft-argmin /
  direction-aware / Set-Transformer with positional-bearing info) recover the OOD
  tail without re-introducing order-sensitivity through the back door?
- Architecture-vs-scheme: can a **training-scheme** intervention induce tail
  competence on the SAME fixed-order head — the more important finding per kkanbu?
