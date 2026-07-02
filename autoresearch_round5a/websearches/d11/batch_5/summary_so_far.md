# Summary so far — Stream `d11`, Batch 5

## Current state relevant to this stream

d11 is an **inference-only post-hoc safety-filter tuning stream** (§12.7 tuning-by-negation)
wrapped around the **FROZEN d07-B1 armA champion** (`dagger_student`, 75D obs, core MLP
[512,256,128]) — no retraining, no gradients, no weight/loss/architecture change. The same
frozen base policy the sibling d07-B4 τ-filter grid uses.

**Benchmark (re-derived, not hardcoded):** there is no `state/anchors/d11.json`; d11's anchor is
`d07-B1` (`anchor_reference` in every d11 card) = frozen-champion composite **87.28 ± 0.56**
(WEIGHTED 6-density composite, weights [1,1,1,1.5,2,2.5]/9.0; per-density central tendency = mean
per ADR 0003; cross-density aggregate weighted). Stream prior best = **d11-B2 = 87.96 ± 0.83**.
Any composite inside a CI band is seed/eval noise, not a real lift. (Cross-stream, the current
best is the d07-B4 τ-filter surface, candidate ~95.17 single-seed / d07-B3 92.43 3-seed — context
only.)

**Dominant failure mechanism (d11-B4 card parts 6–7, `experiment_cards/d11/batch_4/B4.json`):**
δ0.16 tail failures are **collision-dominated, heading-COMMITTED contacts** (closing commanded-vx
median −0.42 m/s at δ0.16 — already braking into contact). B4's clearance-gated forward-speed cap
was **INERT / FLAT-NULL** (3-seed best arm gate_0.4 = 87.70 ± 0.11, below B2's 87.96) because it is
**the wrong channel applied too late**: the closing-cone gate fires at ~0.29 m near-contact (96% of
fires in [0.25,0.30] m, essentially never in the intended 0.3–0.6 m anticipatory band) because the
frozen champion has already steered/decelerated away from anything it detects earlier — so `c_gate`
is not the effective lever. Paired min-clearance CDFs (gate vs cap_off) are statistically
indistinguishable (KS 0.073, +1.7%-of-a-radius mean shift): the cap changes how HARD you hit, not
WHETHER. A vx-cap with vy/vyaw frozen cannot re-route a committed heading. The 0% fall-rate is a
decel-clamp **stability-neutrality** guarantee, not impact softening (genuine safety property,
composite-null).

## Relevant prior websearch (batch 4, `websearches/d11/batch_4/report.md`)

Grounded three field primitives: (1) post-hoc CBF-QP minimal-modification filter over a FIXED
nominal policy (arXiv 2410.11157); (2) clearance-conditioned monotone velocity scaling + collision-cone
approach-gating (arXiv 2309.09393; MDPI RS 12(6):975); (3) bounded admissible decel budget the frozen
loco layer absorbs (arXiv 1903.08327). Key flags carried forward: the field uniformly NAMES this a
**distinct runtime module** (safety filter / shield / CBF-QP), never a policy hyperparameter; the named
ALTERNATIVE is end-to-end learned avoidance (Omni-Perception arXiv 2505.19214) which the frozen-wrapper
deliberately avoids so gains stay attributable.

## The B5 boundary-condition question (d11-B4 part 7)

The **channel × timing** boundary: early-trigger + direction-reroute WORKS (sibling d07-B4 τ-filter
folds closing SPEED into an EARLY trigger and re-routes DIRECTION via a steering-deviation budget,
best cell 95.17), late-trigger + speed-only does NOT (d11 gate). Note **d07-B4 already occupies the
"early + direction-reroute" niche** — kkanbu may want d11-B5 to DIFFERENTIATE (a distinct inference-time
construct) or to PIVOT. Hard constraint: any reroute must be a **legal inference-only filter** on the
frozen champion (no retraining; policy-side wrapper, must NOT touch the immutable six-density evaluator).

## Known open questions
1. Can a post-hoc **steering shield** (modulate vy/vyaw, not vx) on the same frozen champion recover
   the direction-reroute gains without retraining — and how does it differ from d07-B4's τ-filter?
2. Does the win track **channel × timing** (factorized ablation: trigger timing × actuated channel)
   rather than the shield's mere existence?
3. What inference-time **time-to-contact / reachability** gate fires early enough (0.3–0.6 m band)
   given the champion already avoids what it detects earlier — i.e. an anticipatory trigger that does
   not depend on the champion's own closing behavior?
