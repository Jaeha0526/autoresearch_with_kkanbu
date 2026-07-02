# Brainstormer Report — Stream `pil_control`, Batch 3

**Stream**: pil_control
**Batch**: 3
**Total iterations**: 2 (turn 1 = full design; turn 2 = completion of a token-truncated tail — same session, no new context needed)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist)

## Slot
- **Category**: multimodal-BC-head-swap (categorical / discretized output)

- **Motivation** (kkanbu, verbatim): "The B2 superposition work already told me exactly what the timeout minority IS — a mode-averaging pathology. The demos are bimodal at ±0.75 on vyaw (turn-left-OR-right to escape), and an MSE head has no choice but to regress the conditional mean toward ~0, so it dithers in open 1.71m clearance and runs the clock out (|vyaw| 0.72 demonstrated vs 0.20 emitted, 22/29 net-stationary). This isn't a coverage problem — B1 killed that — it's a representational one baked into the head. ... the head is the exact lever. I want the cleanest possible single-axis cut so the attribution stays honest."

- **Concrete config** (kkanbu, verbatim + assembled):
  - **(A) Head form = CATEGORICAL, not MDN.** "The MDN buys me two failure modes I don't want polluting a clean attribution: a #components-a-priori knob and mode-collapse — both of which would make a null result un-interpretable. The discretized head has NO component-count knob and NO mode-collapse mode, curse-of-dim doesn't bite because the effective action is 2D (vy frozen). **K=21 bins per dim** over the empirical velocity ranges, **cross-entropy loss**. Deploy rule: **ARGMAX, not expected-bin** — expected-bin re-introduces the very averaging I'm trying to kill (it would average the two argmax peaks back toward 0). I accept quantization jitter as the watched cost."
  - **(B) Which dims**: "BOTH vx and vyaw get the categorical head — it's one head form over the 2D action, and forcing vx unimodal by hand would be an untested second assumption; the categorical form represents unimodal vx fine, so keep the mutation uniform and clean. **vy stays FROZEN=0.**"
  - **Frozen / immutable**: core MLP [512,256,128]; v5_clean demos; action_history_len=0 (66D obs); lr 1e-3 cosine, batch 1024, warmup 1000; Go1NavigationForestEnvV5; six-density eval.
  - **Differs from B0**: "ONLY the output layer (3D linear -> 2 x 21-bin logits, vy pinned) and the loss (MSE -> cross-entropy)."
  - **(C) CONTROL arm**: "a **FRESHLY-TRAINED deterministic/MSE head at matched protocol** (same seed set, same steps, same everything), NOT the 2024 single-seed anchor 78.72. ... both arms run the 1+2 seed staging, and the delta is head-vs-head at matched protocol. The 78.72 anchor stays as a sanity cross-check only."
  - **(D) §5 legality**: "core MLP is untouched (immutable satisfied); the output head is an auxiliary module around the frozen core, and swapping the loss/head is the single experimental axis. Yes — legal single-axis mutation for a paradigm stream: the categorical-head arm vs the deterministic/MSE arm differ in exactly one thing, output-head-plus-loss, everything else held at the matched protocol."
  - **Analysis-time guard requested by kkanbu**: "yes, guard it at analysis time — with K=21 bins the argmax can chatter across adjacent bins near a decision boundary and masquerade as sign-change churn. I want a bin-adjacency measurement ... report churn both raw and after collapsing adjacent-bin flips."

- **Expected outcome** (kkanbu, verbatim): "I expect this to be a POSITIVE BOUNDARY RESULT, not a composite mover. ... at δ0.16 escape events I expect |vyaw| to climb off 0.20 emitted toward the 0.72 demonstrated (call it 0.45–0.65 realistically), with sign-change churn dropping from 0.214 toward ~0.10 because argmax commits to one mode instead of dithering across the mean. That should meaningfully cut the δ0.16 timeout rate — from ~8-10% toward ~2-4% ... But the composite vs anchor 78.72 I expect ~flat to +1: the δ0.16 majority failure is collision, and collisions are governed by the SHARED frozen-brake ceiling both arms inherit — this head doesn't touch that. So the honest claim is: timeouts close, decisiveness rises, composite barely moves because the collision ceiling is upstream of what this lever controls."

- **Expected falsification** (kkanbu, verbatim): "Hypothesis H — that a categorical multimodal output head restores committed escape steering at δ0.16 — about stream pil_control is FALSIFIED if the categorical arm does NOT drive the δ0.16 timeout rate down by a meaningful margin (e.g. <2pp absolute drop) OR does not lift δ0.16 escape-event |vyaw| toward 0.72 with reduced sign-change churn, AND it is EQUALLY falsified if the timeout drop is merely traded into collisions (δ0.16 collision rate rises to absorb the closed timeouts, composite flat by substitution) or if any low-density band δ0.01–0.08 regresses relative to the MSE arm."

- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR only: 66D obs, no new perception. (2) Loco frozen: BC on high-level velocity, joint checkpoint untouched. (3) Env fundamentals fixed: Go1NavigationForestEnvV5, 30x30, obstacle-gen unchanged. (4) Eval pipeline fixed: six-density sweep + fixed weights; argmax is a within-policy inference rule, not an eval change. (5) Data scale fixed: reuses v5_clean, no regeneration/10x. (6) Core MLP [512,256,128] immutable: only the post-core output layer + loss change (aux module around frozen core) — this is the deliberate experimental variable, core is untouched. (7) Env = Go1NavigationForestEnvV5. (8) No curriculum: BC on fixed v5_clean (δ=0.04), no density/room/reward schedule; lr cosine is optimization-side (permitted). No VIOLATION -> no neutral clarifying iteration was needed.

- **Anchor reference**: `null` (paradigm stream — per ADR 0009 paradigm streams carry `anchor_reference=null`; the own-stream anchor pil_control-B0 = composite 78.72 in `state/anchors/pil_control.json` is the number-to-beat / sanity cross-check, but the primary comparison per kkanbu is head-vs-head against the freshly-trained matched-protocol MSE control arm). Matches B2's `anchor_reference: None`.

- **Source iteration**: [iteration_1.md](iteration_1.md) (category/motivation/config A-C) + [iteration_2.md](iteration_2.md) (config D + expected outcome + expected_falsification + jitter guard)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | multimodal-BC-head-swap (categorical) | Swap B0's deterministic/MSE velocity head for a per-dim K=21-bin CATEGORICAL head (cross-entropy, argmax deploy) on vx & vyaw with vy frozen=0; core MLP [512,256,128] + all hyperparameters + v5_clean demos held at B0; head-vs-head against a freshly-trained matched-protocol MSE control (both 1+2 seeds); attacks the δ0.16 mode-averaging timeout minority | filled |
