# Iteration 2 — Stream `pil_control`, Batch 3

## Prompt to kkanbu
(Continuation request — the iteration-1 answer was truncated by max_tokens right at "(D) Legal under §5: core MLP is untouched (immutable satisfied); output head is an au...". Asked kkanbu to COMPLETE only the remaining fields, confirming the already-captured category/motivation/config A-C.)

Please COMPLETE from that point, tersely:
(D) Finish the §5 legality confirmation (core MLP frozen; output head + loss the experimental variable; legal single-axis mutation for a paradigm stream — yes/no + one line).
- expected outcome: which metric moves and by how much vs anchor 78.72 composite AND vs the δ0.16 timeout rate (~8-10% today), δ0.16 |vyaw| (0.20 emitted, 0.72 demonstrated), vyaw sign-change churn (0.214). State explicitly whether the COMPOSITE moves much or whether this is a positive boundary result (timeouts close, composite ~flat because collision majority is the shared frozen-brake ceiling).
- expected_falsification: ONE sentence, mechanism-aware two-sided ('...FALSIFIED if...'), requiring BOTH δ0.16 timeout↓ AND |vyaw|→0.72 with reduced churn, guarding against the two cheats (timeouts traded into collisions; low-density bands regressing).
- one line on whether argmax quantization-jitter should trigger a guard/measurement at analysis time.

## kkanbu response (session 1f958ff1-dfc6-45af-9af1-9b4c284a3809, learn=False, confidence 0.61 / llm_confidence 0.55, flagged=false)

> (D) Legal under §5: core MLP is untouched (immutable satisfied); the output head is an auxiliary module around the frozen core, and swapping the loss/head is the single experimental axis. Yes — this is a legal single-axis mutation for a paradigm stream: the categorical-head arm vs the deterministic/MSE arm differ in exactly one thing, output-head-plus-loss, everything else held at the matched protocol.
>
> Expected outcome: I expect this to be a POSITIVE BOUNDARY RESULT, not a composite mover. Mechanism: the categorical head lets vyaw express a multimodal escape distribution instead of regressing to a mealy-mouthed mean, so at δ0.16 escape events I expect |vyaw| to climb off 0.20 emitted toward the 0.72 demonstrated (call it 0.45–0.65 realistically), with sign-change churn dropping from 0.214 toward ~0.10 because argmax commits to one mode instead of dithering across the mean. That should meaningfully cut the δ0.16 timeout rate — from ~8-10% toward ~2-4% (indecisive hovering is precisely the timeout failure). But the composite vs anchor 78.72 I expect ~flat to +1: the δ0.16 majority failure is collision, and collisions are governed by the SHARED frozen-brake ceiling both arms inherit — this head doesn't touch that. So the honest claim is: timeouts close, decisiveness rises, composite barely moves because the collision ceiling is upstream of what this lever controls.
>
> Expected_falsification: Hypothesis H — that a categorical multimodal output head restores committed escape steering at δ0.16 — about stream pil_control is FALSIFIED if the categorical arm does NOT drive the δ0.16 timeout rate down by a meaningful margin (e.g. <2pp absolute drop) OR does not lift δ0.16 escape-event |vyaw| toward 0.72 with reduced sign-change churn, AND it is EQUALLY falsified if the timeout drop is merely traded into collisions (δ0.16 collision rate rises to absorb the closed timeouts, composite flat by substitution) or if any low-density band δ0.01–0.08 regresses relative to the MSE arm.
>
> On quantization jitter: yes, guard it at analysis time — with K=21 bins the argmax can chatter across adjacent bins near a decision boundary and masquerade as sign-change churn. I want a bin-adjacency measurement so I don't misattribute quantization dither to genuine decisiveness or its absence; report churn both raw and after collapsing adjacent-bin flips.

## Immutables self-check (§4.5, run on the assembled config; all positive evidence)
1. LIDAR only: obs=66D (base + 64 LIDAR, k=0); head swap adds no perception — OK
2. Locomotion frozen: BC learns high-level 3D velocity; loco joint checkpoint never loaded for gradients — OK
3. Environment fundamentals fixed: same Go1NavigationForestEnvV5, 30x30 m, obstacle-gen untouched — OK
4. Evaluation pipeline fixed: six-density sweep + fixed composite weights; argmax is a within-policy inference rule, not an eval-pipeline change — OK
5. Training-data scale fixed: reuses v5_clean.hdf5 (~10k-scale), no regeneration, no 10x — OK
6. Core MLP immutable: [512,256,128] untouched; only post-core output layer (3D linear -> 2x21-bin logits, vy pinned) + loss (MSE->CE) change; head is aux module around frozen core — OK
7. Env = Go1NavigationForestEnvV5: unchanged — OK
8. No curriculum: BC on fixed v5_clean dataset (δ=0.04 provenance), no density/room/reward schedule across steps; lr cosine is optimization-side (permitted) — OK
All 8 clear -> proceed to break. No VIOLATION; no neutral clarifying iteration needed.

## Status
- Slot covered: yes (full schema: category / motivation / concrete config A-D / expected outcome / expected_falsification)
- Skipped this turn: no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
