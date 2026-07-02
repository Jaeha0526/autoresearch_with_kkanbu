# Summary So Far — Brainstormer, Stream `pil_control`, Batch 2

## 1. This stream-batch's websearch findings
(`autoresearch_round5b/websearches/pil_control/batch_2/report.md`, "For the brainstormer")
- **The B1 under-training diagnosis is literature-backed -> a fixed-budget re-run is the safe primary.** Input-noise injection GENERALLY INCREASES convergence time (the net must learn to ignore the noise) and is formally Tikhonov regularization (Bishop 1995; Wang et al. PMC2771718). Clean-BC early-stop patience genuinely under-trains a noise-augmented run; noise-regularized nets reach near-optimal WITHOUT explicit early stopping -> cleanest, lowest-variance protocol is `--no-early-stopping` to a fixed ~150-200k budget so all seeds >= the anchor's ~133-143k. (iter 2; PMC2771718)
- **Do NOT select checkpoints by BC val-loss.** Offline/val-loss does NOT track closed-loop success (Foster et al. NeurIPS 2024: 17.3% vs 54.4% closed-loop success at *equal* one-step error -> compounding error to OOD states; offline model selection is a known-hard problem, Tang & Wiens MLHC 2021). Recommendation: SAVE intermediate checkpoints (~every 25k) and select/report by the closed-loop 6-density weighted composite -- this also directly yields the OOD-vs-step curve B1 lacked. (iter 1+2)
- **If keeping early-stopping, it must be calibrated FOR the augmented run** (larger patience 50-80 + larger val_split 0.01-0.02 + smoothed val signal) -- but `--no-early-stopping`+fixed-budget is preferred. (iter 2)
- **Secondary d0.16 lever = augmentation-strength ANNEAL-DOWN** (NoisyRollout 2025): reduce noise strength late to recover input authority. But schedule DIRECTION is unsettled (ASR uses the opposite, Braun 2016) -> exploratory single arm, NOT the main bet; confirmation FIRST. (iter 2)
- **Statistical bar reminder:** to convert FAVORABLE->CONFIRMED the 3-seed bootstrap CI lower bound must clear 80.72 (+2pp over the 78.72 anchor), not just the mean; mind the ~1.4pp determinism floor. (iter 2)

## 2. Project conventions for this stream (program.md §12.4, verbatim)
- "Action space: 3D velocity directly (Behavior Cloning on `(75D_obs, 3D_vel)` pairs)"
- "Network: `StudentPolicyNetwork` (75D -> core MLP -> 3D output) ... the `[512,256,128]` core MLP is set by the PIL training configs ... that's the immutable core."
- "Default config: `src/navigation/configs/pil_forest_config.py`" ; "Demo dataset: `data/imitation/forest/v5_clean.hdf5`"
- "Default training hyperparameters: 600k steps, batch 1024, learning rate 1e-3, cosine schedule, 1000 warmup steps"
- "Action-history length: `action_history_len` (k in {0,1,2,3}) tunable per §5 ... the batch-0 anchor may differ in obs dim from later experiments." (Anchor and B1 both run k=0 / 66D; this batch keeps k=0 for a clean comparison.)

## 3. Within-stream prior cards (R5)
- **`pil_control-B0`** (anchor, `state/anchors/pil_control.json`): human-seeded BC velocity, k=0/66D, mlp [512,256,128], lr 1e-3 cosine/600k-horizon (early-stopped ~143k, best 133k), dataset `v3_clean.hdf5` (== `v5_clean[:, :66]`). **composite_weighted = 78.72, single-seed (2024), zero-width CI, NON-provisional.** Per-density 0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | 0.12:70 | 0.16:62. Dominant failure = dense-density OOD collision collapse. Anchor recipe block in `experiment_cards/pil_control/batch_0/B0.json` `recipe`.
- **`pil_control-B1`** (batch 1, `complete`): single mutation = training-time LIDAR augmentation (beam-dropout p=0.15 + Gaussian jitter sigma=0.025 on obs[2:66]) on the B0 recipe. **3-seed mean composite = 81.11 +/- 2.75 (bootstrap 95% CI [78.17, 83.67]); +2.39pp over anchor.** Verdict: **FAVORABLE-but-INCONCLUSIVE** -- falsification clause survives on the mean (+2.39 >= +2pp) but the CI lower bound (78.17) sits AT the anchor (78.72), so the gain is NOT statistically robust at n=3.
  - **Part 6 (mechanism, 3-turn, well-established):** the augmentation is a REAL input-noise regularizer on the LIDAR->velocity map -- damps LIDAR-Jacobian gain ~37%, ~2x smoother steering, wider obstacle berth, while PRESERVING proximity-scaled attention (near/far ~3.4x). Gain concentrates exactly in the moderately-cluttered d0.08 (+4.7) / d0.12 (+6.7) band; in-distribution dips ~1.3pp; d0.16 ~flat (+1.0).
  - **Part 6/7 (the binding diagnosis):** early-stopping (patience-20, eval_freq 500, val_split 0.001) was calibrated for CLEAN BC. Augmentation raises the clean-val floor ~18% + adds noise -> new val minima dry up early -> seeds truncate at best_step 72k / 68.5k / 116.5k vs the no-aug anchor's 133k (seeds 1,2 stop ~62k steps short -> **under-trained**). **Composite tracks recovered LIDAR authority / training length, NOT clean-val quality** (corr(best_step,composite)=+0.758; corr(best_val,composite)=-0.433). Longest-trained seed (s3) recovered the most LIDAR authority and scored best (83.67). Clean-val early-stop gates on a signal DISSOCIATED from the closed-loop OOD objective.
  - **Part 7 primary batch-2 direction (verbatim intent):** re-run B1's EXACT recipe with MATCHED/LONGER training so all seeds reach >=143k (`--no-early-stopping` to fixed ~150-200k, OR much larger patience + larger val_split); SAVE intermediate eval checkpoints (~every 25k) to measure the OOD-vs-step curve directly. "The single highest-value next experiment for the stream."
  - **Part 7 secondary direction:** the d0.16 ceiling is a SEPARATE geometric/speed-caution mechanism; possible augmentation-strength schedule or speed-caution supervision -- but confirmation should come FIRST.

## 4. Cross-stream R5 cards relevant to this stream
None. No other stream's part 7 references pil_control's BC training protocol; this is a self-contained within-stream confirmation.

## 5. Reopen candidates in this stream
None. B1 `reopen_candidate: false`. (B1's part-7 "secondary" d0.16 lever is a future direction, not a skipped/reopen candidate.)

## 6. What is UNKNOWN
1. **Does matched-length / no-early-stopping training of B1's IDENTICAL recipe lift the under-trained seeds (1,2: 82k/78.5k) toward seed_3's 83.67, and tighten the bootstrap CI lower bound above the +2pp robustness bar (80.72)?** B1 has only indirect cross-seed evidence (corr(best_step,composite)=+0.758); no intermediate eval checkpoints exist, so the under-training story is correlational, not causal.
2. **Is ~81-83 the augmentation ceiling, or just the early-stop-truncated value?** Needs the OOD-vs-step curve (composite at 25k/50k/.../175k) -- does composite still climb past the anchor's 133k, plateau, or overfit?
3. **Does composite-based checkpoint selection (vs val-loss `best/`) recover additional headroom?** B1 confirmed val-loss is a poor closed-loop proxy; selecting the closed-loop-optimal checkpoint should add ~0.5-1.5pp and is the correct protocol.
4. **Does recovered LIDAR authority from longer training itself move d0.16** (the separate geometric ceiling), or does d0.16 need a distinct lever? (Measure before adding the secondary d0.16 anneal arm -- part 7 sequencing.)
