# Summary So Far — Stream `pil_control`, Batch 4

## Current state relevant to this stream
pil_control is the BC → 3D-velocity line (privileged expert → 64D-LIDAR student → velocity commands),
core MLP `[512,256,128]`, v5_clean demos, train density δ=0.04 only.

**Benchmark anchor** (`state/anchors/pil_control.json`): B0 `composite_weighted = 78.72` (single-seed 2024,
CI collapsed to the point — treat any within-noise claim conservatively). Per-density success: δ0.01 99.0,
δ0.02 98.0, δ0.04 92.0, δ0.08 83.0, δ0.12 70.0, δ0.16 62.0. The high-density bands (δ0.12/0.16) are where
the stream bleeds.

**Most-recent card = pil_control-B3 (`experiment_cards/pil_control/batch_3/B3.json`, status complete)** — the
round's best imitation-stream WIN. A per-dim **K=21-bin CATEGORICAL argmax** velocity head (vx & vyaw, vy
frozen=0) beat a matched-protocol **MSE** head by **+4.54 pp [+3.83,+5.00]** (3-seed, CI excludes 0,
non-overlapping): 85.87 vs 81.33, **+7.15 over anchor**. Mechanism (card parts 6-7, verbatim spine): a
**representation→timing→outcome** chain. The argmax head can only emit bin-center MODES, so under the demos'
bimodal ±0.75 escape-turn it snaps to one mode and commits EARLY (onset-to-peak lag median-0, holds ~47
steps, clears at 0.83m). The MSE head regresses the conditional MEAN → hedges in a 0.1-0.4 dead-zone (40% of
near-obstacle mass) → LATE panic spike (lag 2.76s) → collides at 0.60m. Decisiveness is **TIMING enforced by
REPRESENTATION, not magnitude** (MSE peaks harder 0.91 vs cat's capped 0.73 and still collides). The δ0.16
win is +10.67pp, ~78% collision-reduction. Honest cost: sparse-side (δ0.01-0.02) phantom-turning /
spurious mode-lock, small path-efficiency loss, no success loss.

## kkanbu's committed B4 direction (B3 card part 7)
KEEP the categorical head but **persist and READ the eval bin POSTERIOR directly** (currently thrown away —
bimodality is *inferred* from emitted commands, not read off the head). Then **stratify the residual ~19%
δ0.16 collisions** (only ~27% hedge-preceded → a DIFFERENT, non-mode-averaging failure mode) by posterior
**ENTROPY at the commit step**:
- high-entropy bimodal *wrong-side* commits → fix lives in DECODE/ARBITRATION (sampling or a
  commitment-consistency term) — the head story extends;
- confident low-entropy *wrong* commits → it's a PERCEPTION/observation limit, NOT a head problem → move
  the lever to training-scheme / observation, not architecture.
This experiment **tells the two remaining failure modes apart**. Reading posterior + entropy-stratification
is DIAGNOSTIC (legal). §5 flag: a *sampling* decode is legal; a new *commitment-consistency loss term* is a
bigger-than-single-axis change (surface it as a potential §5 / attribution-cleanliness risk).

Promoted tools already exist: `commitment_representation_signature.py`, `density_robust_commitment_falsifier.py`.

## Relevant prior websearch (batch_3 report)
The δ0.16 timeout/collision class is the CANONICAL multimodal-BC failure ("steer left OR right → MSE
interpolates straight into obstacle"). Categorical bin heads represent multimodality without collapsing to
mean; curse-of-dim does NOT bite the 2D effective action. Diffusion/IBC-EBM/IMLE/flow REJECTED for
attribution cleanliness.

## Known open questions for B4
1. When the categorical head commits to the WRONG side, is it bimodal-and-picks-wrong (high posterior
   entropy → arbitration/decode) or confident-but-wrong (low entropy → perception limit)?
2. Best inference-time decode for a multimodal categorical policy that AVOIDS both argmax mode-thrash and
   expected-bin mean-collapse (sampling? MAP-with-hysteresis? commitment/consistency across steps?)?
3. Is entropy the right stratifier, or does calibration/temperature matter for reading BC posterior confidence?
