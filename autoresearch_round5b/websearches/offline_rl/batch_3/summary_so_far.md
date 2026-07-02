# summary_so_far — Stream `offline_rl`, Batch 3

## Current state relevant to this stream

**Benchmark / bar.** The stream's own batch-0 anchor (`state/anchors/offline_rl.json`)
is a 3-seed (seeds 1,7,42) human-seeded B0 with **`composite_weighted` = 62.98
[CI 60.44, 65.94]** (WEIGHTED composite, per-density central tendency = mean per
ADR 0003; cross-density aggregate is the weighted sum / divisor 9.0). Per-seed
composites: 60.44 / 62.56 / 65.94. Any batch-3 composite inside [60.44, 65.94] is
within seed noise and NOT a meaningful improvement. Per-density anchor success
falls off steeply in the OOD tail: 0.08~67%, 0.12~45%, 0.16~35% — that up-weighted
tail (weights 1.5/2.0/2.5) is where a real gain must show.

**Caveat on the anchor's architecture (program.md §12.3, B0 card).** The B0 anchor
was trained as a `LIDARAttentionGaussianActor` with **actor AND critic width
[256,256] + LIDAR-attention**, NOT the (512,256,128) core. The (512,256,128)
**POLICY** core is the §5 immutable for all batch-1+ slots; the **VALUE/critic net
is a separate component**, and the anchor itself ran a narrower [256,256](+attn)
critic. This is the load-bearing reading for batch-3 (see "Known open questions").

**Dominant failure mechanism (from B2.json parts 5-7 — the decisive diagnostic).**
The B1->B2 arc mis-diagnosed the failure as an ACTOR problem. The 3-turn B2
mechanism analysis localizes it instead to a **CRITIC / VALUE-NETWORK BOOTSTRAP
DIVERGENCE**:
- q_mean & v_mean inflate in lockstep far past physical scale (B2-s1 final
  q_mean=254, |q|max=441); the critic TD/Bellman loss (`val_q_loss`) spikes to 1074.
- It is **instability, not a stable-but-large value**: 3/4 runs sign-flip q_mean
  post-warmup (B2-s1 4x, B1-s2 5x), lurching to ~587 between adjacent eval points.
- The blowup is **UNIVERSAL across all B1 seeds AND B2** — even B1's "converged"
  68.11 seed_1 has its critic blow up to q_mean~262 (it was just a benign STABLE
  plateau that let the actor catch one clean checkpoint window at step 10k).
- Both prior batches put every regularizer (dropout, LayerNorm, actor-wd, actor-LR
  drop, tau change) on the **ACTOR**, which already has grad-clip 1.0 and is the
  most-protected net. The **CRITIC (LR 3e-4 unchanged, NO grad-clip, NO dropout)**
  is the least-protected and is the net that diverges.
- Architectural-diff inference: stable B0 used [256,256]+attention critic; B1/B2's
  divergent value net is a deepened, attention-stripped [256,256,256] at 3e-4 with
  no grad clip. (B0 curves are pre-launch, not archived — inference, not measured.)
- Consequence: **k=1 anti-freeze was never fairly tested** — both prior batches
  measured a diverged actor dragged along by a diverged critic. B2-s1 (61.28) sits
  inside B1's 60-62 diverged band; the lever moved nothing.

**Batch-3 direction (B2 part-7).** Fix the CRITIC/value side FIRST with a single
value-side lever, re-gate convergence with
`tools/iql_critic_bootstrap_divergence_probe.py` before reading any composite,
keep the (512,256,128) actor + k=1, then re-test k=1. Candidate single levers
(priority by mechanism fit): (1) lower CRITIC/value LR 3e-4->1e-4; (2) **add
gradient clipping to the Q/V optimizers** (cheapest code change; critic has none);
(3) slow target-network / Polyak update; (4) CQL conservatism (cql_alpha) to curb
Q overestimation; (5) revert value net toward anchor width [256,256](+attn) if the
deepened value net is the specific culprit — keeping the ACTOR on the core.

## Relevant prior websearch (batch_2/report.md)

Batch-2's search served the (then-current, since-overturned) ACTOR hypothesis:
AWR + unimodal-Gaussian over-weighting (Park 2024), actor Dropout 0.1-0.2 + wd
(Beeson 2024 ~+6%), action-history/inertia anti-freeze, GuDA/S4RL slice-only
augmentation. Those findings targeted the actor/extraction side and are now
**largely off-target** for batch-3, whose fault is the critic. The one carry-over
worth re-checking is whether expert-only OOD coverage (Park 2024 "coverage beats
optimality") is the residual ceiling once the critic is gated converged.

## Known open questions

1. Which **single value-side lever** most reliably bounds a wide/deep TD-bootstrap
   critic in offline RL — Q/V gradient clipping, critic-LR drop, slower Polyak, or
   LayerNorm on the value net (the "DR3 / LayerNorm-stabilizes-value" line)?
2. Is the runaway driven by **value OPTIMISM/overestimation** (-> CQL/conservatism
   is the right tool) or by **pure TD-bootstrap instability / feature co-adaptation**
   (-> LayerNorm/DR3/grad-clip is the right tool)? B2 evidence (sign-flips, TD-loss
   >1000) leans toward instability.
3. Does field evidence specifically implicate **WIDE/DEEP value networks** as
   harder to stabilize under TD bootstrapping (justifying lever 5, narrowing the
   critic), independent of the actor core?
4. Is **expectile-regression (IQL value loss)** itself a known source of value-scale
   instability at higher expectile, interacting with width/LR?
5. §5 confirmation: does adding LayerNorm/grad-clip to — or narrowing — the
   separate VALUE/critic net violate the (512,256,128) POLICY-core immutable? (Read:
   no — the critic is a distinct component and the anchor itself used a narrower
   critic. Flag for brainstormer to confirm.)
