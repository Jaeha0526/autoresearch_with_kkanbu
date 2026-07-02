# Brainstormer Report — Stream `d07`, Batch 2

**Stream**: d07 (HYBRID — combination/improvement; §12.6)
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: cross-paradigm hybrid — transfer of a CONFIRMED sibling perception mechanism (d08-B2 attention-over-beams LIDAR head) onto the PIL-Control velocity-BC base, COMBINED with a §5-legal fixed-dataset near-obstacle reweighting of the BC loss (Balanced-BC / DR-BC, input-conditioned). B1's harmful consistency loss + density-augmentation are DROPPED.
- **Motivation**: d07-B1 was robustly falsified (−4.76 composite) because its same-scene consistency loss achieved density-invariance by DESENSITIZATION — it halved the LIDAR→command Jacobian and damped the LIDAR→yaw channel most (0.45×), precisely the A*-expert's SOLE evasive primitive → 67% straight-in, no-brake collisions. The websearch + B1 part-7 isolate two complementary, §5-legal levers that act on near-obstacle frames in the SAME direction: (a) d08-B2's CONFIRMED attention head supplies the CAPACITY to read near-obstacle geometry (3-seed R=0.821, LIDAR→yaw gain rises 69–292× as obstacles close); (b) near-obstacle reweighting supplies the INCENTIVE to FIT the expert's rare-but-present yaw response there, which B1's averaged-MSE + clean-val early-stopping under-fit. Tests whether authority-preserving perception + a yaw-fit incentive convert d07-B1's straight-in collisions into evasions, up to the BC yaw-only support ceiling.
- **Concrete config**:
  - *Vehicle = d08-B2's exact confirmed recipe* (perception side held as a confirmed quantity): PIL-Control velocity BC via `bc_trainer.py`, `architecture_type="lidar_attention"` (per-beam token + 4-head self-attention, lidar_hidden_size=64, sigmoid per-beam weights, unpooled concat into core). Data `data/imitation/forest/h1_clean.hdf5` (k=1, 69D — SAME pre-sliced file d08-B2 reused; no regeneration). Optimizer matched to d08-B2: 600k steps, batch 512, LR 1e-3 cosine, warmup 1000, min-lr-ratio 0.01, patience 50, min-improvement 0.001, eval-freq 2000. **Core-MLP guard: fusion_hidden_sizes=(512,256,128) override + pre-train assert** (same triple-guard d08-B2 used).
  - *New lever 1 — near-obstacle reweighting (the ONLY new variable vs d08-B2)*: per frame `p_i = 1 − clip(min(obs[2:66]), 0, 1)` (closeness from the nearest LIDAR beam); per-sample weight `w_i = 1 + beta·p_i^gamma`, **mean-normalized to 1.0 per minibatch** (keeps effective gradient magnitude/LR comparable). Weighted BC loss `= mean_i(w_i · MSE(π(obs_i), a_expert_i))`. Pin **beta=3.0, gamma=2.0** (bounded, input-conditioned — NOT residual-focal, to avoid the websearch-flagged noise-amplification on the attention encoder). seed-1-only sweep `beta∈{2,3,5}, gamma∈{1,2}` ONLY if seed-1 underperforms d08-B2's R=0.821.
  - *New lever 2 — tail-aware checkpoint selection*: best checkpoint by BLENDED val `= 0.5·global_val_MSE + 0.5·near-obstacle-weighted_val_MSE` — recovers the tail (fixes B1's clean-val under-fit) without abandoning ID base success (guards d08-B2's seed-2 ID variance).
  - *Eval*: unified six-density sweep via `configs/Go1NavigationForestEnvV5/pil_control/evaluation_config.py` (`pil_mode=True`, k=1 auto-derived from 69D ckpt, absolute frozen-loco path 000100270080, XLA-determinism flags). Seeds 1+2 staged (§4.4); gate seed 2/3 on seed-1 not cratered.
- **Expected outcome**: PRIMARY = OOD tail recovery — d07-B2 tail (δ=0.12/0.16) success mean rises ≥+4 pp above d07-B1's 59.33% (toward the anchor's 66.0%); high-density collision rate (d07-B1: 28.0%/43.7%) falls; straight-in collision fraction drops below d07-B1's 67%; retention R ≥ d08-B2's 0.821. SECONDARY/stretch = composite approaching/at the 78.72 anchor — a strict beat is NOT expected (BC support-bound).
- **Expected falsification**: Hypothesis H_d07-B2 — that transferring d08-B2's confirmed angular-resolution-preserving attention head onto the PIL-Control BC base AND adding a §5-legal near-obstacle reweighting of the velocity-BC loss RECOVERS more of the expert's rare-but-present clutter-conditioned yaw steering, reducing the high-density collision rate — is **FALSIFIED if** the d07-B2 OOD tail (δ∈{0.12,0.16}) success mean does **not** exceed d07-B1's 59.33% by ≥4 pp (above the ±1.4 pp eval floor; XLA-det flags for the ±0.3 pp floor) **AND** the δ∈{0.12,0.16} collision rate does not fall below d07-B1's (28.0%/43.7%) — i.e. neither the attention capacity nor the reweighting incentive produces any measurable tail-collision recovery. A composite beat above the pil_control anchor (78.72) is a SECONDARY/stretch outcome, **NOT** the falsification bar: d07 is plausibly structurally anchor-bounded by the BC yaw-only support limit; RECOVERING to (not beating) the anchor plus the mechanism decomposition (perception-capacity vs yaw-fit-incentive vs the absent brake/strafe primitive) is the deliverable, with the ceiling-break handed to the data-generation track.
- **Immutables self-check**: pass — all 8 §5 immutables respected with positive evidence (iteration_1 §4.5 block). Highlights: (5) reuses the fixed ~10k-scale h1_clean.hdf5 demos and reshapes the LOSS only — ZERO demos added, NO hard-negative synthesis/SAFE-GIL/re-collection (excluded by design); (6) core MLP (512,256,128) held via the fusion_hidden_sizes override + assert, attention is a free auxiliary module; (8) the reweighting weight w_i is a FIXED function of each frame's STATIC proximity, CONSTANT across all training steps — upweighting rare near-obstacle FRAMES of a fixed offline dataset is loss-shaping, NOT varying the training-time obstacle density/room/reward/goal over steps, so it is not curriculum.
- **Anchor reference**: `['pil_control']` (per ADR 0009 — d07 hybrid lineage derives from the PIL-Control BC base; pil_control anchor 78.72 is `provisional: false`, numerically usable per §4.5. The transferred d08-B2 head is a sibling mechanism but d08 is a derived stream, not an eligible paradigm anchor_reference; interesting-threshold = max(referenced anchor means) = 78.72.)
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d07-B1 `reopen_candidate: false`) | n/a | n/a | n/a |

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | cross-paradigm hybrid (mechanism transfer + loss-reshaping) | d08-B2 confirmed attention head + §5-legal near-obstacle BC reweighting on the PIL-Control base, B1's consistency loss dropped; tests yaw-channel RECOVERY vs the BC support ceiling | filled |
