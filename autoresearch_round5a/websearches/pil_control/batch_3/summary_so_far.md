# Websearch summary_so_far — Stream `pil_control`, Batch 3

## Current state relevant to this stream

**Own-stream anchor** (`state/anchors/pil_control.json`): B0 `composite_weighted = 78.72`
(single-seed, CI degenerate). Per-density success: 0.01:99 / 0.02:98 / 0.04:92 / 0.08:83 /
0.12:70 / 0.16:62 (weights 1,1,1,1.5,2,2.5, divisor 9.0). Any claim inside seed noise of 78.72
is NOT a real improvement.

**Latest completed card** (`experiment_cards/pil_control/batch_2/B2.json`, parts 5/6/7):
pil_control-B2 (CCIL corrective-label synthesis, single mutation = dataset only off B0) 3-seed
composite = **79.13 ± 1.17** → anchor 78.72 sits INSIDE the CI ⇒ statistical **NULL / FALSIFIED**.
δ0.16 mean 63.0 (only +2.3 vs B1's 60.7, carried by a SINGLE seed; 2/3 seeds flat at 61.0).
CCIL labels were demonstrably injected (non-trivial frac 0.894, 15% synthetic) yet the tail did
not move ⇒ the δ0.16 tail is NOT a corrective-DATA gap.

**Dominant failure mechanism (B2 part 6 — SUPERPOSITION verdict).** The δ0.16 tail is TWO distinct
structures, seed-stable across all 3 seeds (~3:1 collision:timeout):
1. **COLLISION majority (~28-30%)** — the SAME universal frozen-loco brake ceiling seen in the 5 RL
   streams (pre-contact vx≈0.79, 83% of pre-contact steps vx>0.5: charge-through, no braking). This
   is a locomotion-layer limit, accepted as the shared ceiling, NOT pil_control's to fix here.
2. **TIMEOUT minority (~6-11%, ABSENT in the RL streams)** — a DISTINCT BC-demonstrator-competence
   class. The escape maneuver IS in the demos but is BIMODAL (brake + hard-turn ±0.75 LEFT-or-RIGHT,
   signed mean ≈0). A deterministic/MSE BC head MODE-AVERAGES that symmetric target toward ~0 → weak
   indecisive oscillating vyaw (|vyaw| 0.20 deployed vs 0.72 demonstrated, highest sign-change churn
   0.339) → robot brakes and DITHERS in ~1.7m open clearance → TIMES OUT. Compounded by vy≡0 (no
   lateral DOF) and δ0.04 training coverage.

**B3 thesis (B2 part 7, kkanbu-endorsed).** SINGLE MUTATION off B0: swap the deterministic/MSE vyaw
head for a MULTIMODAL head (small mixture density network / discretized-categorical / normalizing
flow), SAME demos, vy still frozen, nothing else varied — so the bimodal ±0.75 escape is
REPRESENTABLE instead of mode-averaged to 0. Two-sided falsifier: FALSIFIED unless δ0.16 TIMEOUT
rate falls meaningfully AND |vyaw| at δ0.16 escape events rises toward 0.72 with reduced sign-change
churn (NOT by trading into collisions, NOT regressing low-density). If timeouts close but composite
barely moves ⇒ confirms the residual tail is the shared frozen-brake ceiling (a clean boundary result).

## Relevant prior websearch reports

- **batch_1** (`websearches/pil_control/batch_1/report.md`): established BC has NO intrinsic recovery;
  recovery must be SUPPLIED. Levers surfaced: DART input-noise (spent in B1), Stable-BC, TTC-gated
  objective. Held LIDAR encoder fixed for single-density-control cleanliness.
- **batch_2** (`websearches/pil_control/batch_2/report.md`): picked CCIL data-side label synthesis
  (arXiv 2310.12972) — this became B2 and FALSIFIED. Confirmed input-noise/DATA-coverage was the wrong
  lever; the δ0.16 tail is a METHOD ceiling for unimodal fixed-dataset BC, not a coverage gap.

## Known open questions (this batch's search target)

The B2 mechanism reframes the open question from DATA to the POLICY HEAD's representational capacity:
1. What is the MINIMAL / lightest-weight MULTIMODAL action head that lets BC represent a bimodal
   (left-or-right) target instead of mode-averaging it — small mixture density network (few
   components), discretized/categorical action bins, or a lightweight flow — as a SINGLE-MUTATION swap
   on an existing MLP-regression BC recipe (NOT a full diffusion-policy rearchitecture)?
2. Prior art on the specific failure: MSE/deterministic BC collapsing symmetric/bimodal
   demonstrations (turn-left-OR-right obstacle avoidance) to the straight-ahead mean.
3. Multimodal imitation for obstacle avoidance where the demonstrator turns left OR right.
4. Which form is cheapest to attribute cleanly (few added params, drop-in output layer)?

CROSS-STREAM note: pil_control-B3 is DISTINCT from sibling frozen-loco-ceiling fixes (d06 CBDR, d11
inference cap, privileged_rl PBRS, pure_rl decel system-ID) — those attack the shared COLLISION
ceiling; pil_control-B3 attacks the pil_control-DISTINCT TIMEOUT/mode-averaging class.
