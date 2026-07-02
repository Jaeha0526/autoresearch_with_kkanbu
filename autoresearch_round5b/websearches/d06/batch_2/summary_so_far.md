# Summary so far — Stream `d06` (HYBRID), Batch 2

## Current state relevant to this stream

d06 is a from-scratch PPO policy with a **PointNet density-INVARIANT set-encoder
perception head**, built on the privileged asymmetric actor-critic recipe.
`anchor_reference = ['privileged_rl']`; the benchmark bar is the cross-stream
champion **privileged_rl-B0 = 85.83** (single-run anchor, `state/anchors/privileged_rl.json`,
zero-width CI). Per program.md §2 this is the WEIGHTED composite (divisor 9.0,
OOD densities up-weighted 0.08:1.5 / 0.12:2.0 / 0.16:2.5).

**Batch-1 result** (`experiment_cards/d06/batch_1/B1.json`, part 5): 3-seed
composite **85.33 ± 2.61**, CI [82.17, 87.39] — **-0.50 vs the 85.83 bar, CI SPANS
it -> FAVORABLE-but-INCONCLUSIVE**; does NOT clear the +1.5pp falsification
threshold (87.33). Any batch-2 claim landing inside [82.17, 87.39] is within seed
noise and not a meaningful improvement.

**Decisive mechanism (B1 parts 6-7)** -- three findings shape batch-2:
1. The **+8pp delta=0.16 retention win** (72% vs anchor 64%, the round's 2nd-best
   densest cell; robust 70/73/73 across all 3 seeds) is a **PERCEPTION effect** --
   the PointNet density-invariant set-encoder -- **NOT a control-law effect**
   (Turn 1: planar speed un-modulated by density, ratio 0.98-1.01; yaw-modulation
   strength is *inversely* related to composite). This win is the confirmed
   positive to PRESERVE.
2. d06's control law is **"FAST, NO-BRAKE"** (speed pinned ~max ~1.49, timeout~0,
   collision-capped 25.3% @ 0.16). This brake-less law **BREAKS the mid-band**
   (delta=0.12 -8pp, delta=0.08 -3pp, delta=0.04 -4pp vs anchor) -> cancels the
   densest-cell win -> **net composite parity, no gain**.
3. **seed_1 low outlier** (82.17 vs 86-87) = a **CHECKPOINT-SELECTION loss**: it
   over-trained past its reward peak (259.7@146M -> 236.2@final 501M, drop 23.5 vs
   ~7 for s2/s3) and eval used the FINAL 501M checkpoint, not best-by-reward ->
   scored a degraded, collision-prone policy. Cheapest, retrain-free lever.

**Cross-stream contrast (B1 Turn 3, the key insight)**: d06 "fast no-brake" and
privileged_rl-B1 "slow, braked" (collision->timeout caution dial, speed ~1.21,
collision 18%) reach the SAME delta=0.16 lift via **OPPOSITE control -> COMPLEMENTARY**.
d06 has the perception + speed but LACKS the braking; privileged_rl has the braking.

**Failure mode**: collision-dominated at every density, all seeds (collision rises
monotonically with delta; timeout ~0%, falls <=5%). Timeout/stuck is NOT a factor.

## Batch-2 direction (from B1 part-7, priority order)

- **(a) BEST-CHECKPOINT selection** -- eval best-by-reward / tail-aware checkpoint
  instead of the final numbered one (free lever; brax-PPO has no `best/` dir).
  Fixes seed_1; must verify anchor's checkpoint protocol for comparability.
- **(b) ADD a BRAKING / CAUTION control lever** to recover the mid-band
  (delta=0.08-0.12) WITHOUT losing the perception-driven delta=0.16 win -- give d06's
  density-invariant-perception policy the braking-under-clutter privileged_rl has.

## §5-legal knobs (reward, RL-only; constant across steps -- NOT curriculum)

From program.md §12.1: `collision = -10` (tunable weight), `fall = -50`,
`goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`,
`boundary = -0.5`, `velocity_smoothness = -1` (tunable). Per task framing, a
**velocity-dependent collision term** and a **clearance-margin term** (constant
weights) are §5-legal reshaping. Core MLP (512,256,128) immutable; aux modules
free; symmetric-or-privileged critic per the d06 recipe; eval immutable; train delta=0.04.

## Prior websearch (batch-1, `websearches/d06/batch_1/report.md`)

Batch-1 (pre-result) recommended "recipe B": build on privileged_rl with a
density-invariant set-encoder (PointNet) -- which d06-B1 implemented and CONFIRMED.
Also flagged collision-penalty + perception-noise safety caveat. No prior search
on braking reward shaping or PPO checkpoint selection -- those are this batch's gap.

## Known open questions

1. How to induce **braking/slowdown in clutter** within PPO via a fixed reward
   reshaping (velocity-dependent collision penalty / clearance margin / time-to-
   collision) -- without a curriculum, constant weights across steps?
2. Does a **velocity-dependent collision term compose with a density-invariant
   perception head**, or does braking erode the delta=0.16 perception win?
3. **Best-checkpoint selection in PPO** (brax/UGCS) -- best-by-reward/return,
   early-stopping/tail-aware, generalization-gap-aware checkpoint picks.
4. Same lever family pure_rl-B2 is testing -- any shared field signal on
   velocity-dependent collision penalties for navigation.
