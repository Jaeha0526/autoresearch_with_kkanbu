# Brainstormer Report — Stream `d11`, Batch 1

**Stream**: d11 (tuning-within-constraint)
**Committed topic**: `d11_bc_obs_noise` (BC regularization for covariate shift via
training-time LIDAR observation-noise injection). Recommend the orchestrator rename the
stream subdir `d11/` → `d11_bc_obs_noise/` per the placeholder-rename convention.
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a

## Slot
- **Category**: tuning-within-constraint / BC regularization (training-time LIDAR obs-noise injection)
- **Assigned baseline paradigm (upfront, §12.7)**: `pil_control` (BC velocity), recipe =
  `pil_control-B0`.
- **Motivation**: pil_control's BC student overfits the narrow δ=0.04 demo state-distribution
  — success degrades 92%@δ=0.04 → 62%@δ=0.16 (~-30 pp). The composite up-weights OOD
  densities (δ>0.04), so the win is a *flatter* high-density curve. Injecting Gaussian noise
  on the LIDAR inputs during training convolves the demo state-distribution with a noise
  kernel, forcing the LIDAR→velocity map to be smooth around demo states (Lipschitz /
  flat-minima effect; the §5-legal residue of DART covariate-shift remedies). It is a single
  scalar hyperparameter — no new loss, no new paradigm, no architecture change.
- **Concrete config**: `pil_control-B0` recipe verbatim — `algorithm=bc`, `pil_mode=True`,
  env `Go1NavigationForestEnvV5`, `action_history_len=0` (66D, matches the k=0 anchor to
  avoid an obs-dim confound), core MLP `[512,256,128]` + LIDAR attention; `rl_config`:
  `learning_rate=1e-3`, `batch_size=1024`, `lr_schedule=cosine`, `warmup_steps=1000`,
  `min_lr_ratio=0.01`, `seed=42`, early-stopping on; dataset `data/imitation/forest/v3_clean.hdf5`
  (== `v5_clean.hdf5[:, :66]`). **Single change vs B0**: add `obs_noise_std = 0.05` —
  i.i.d. zero-mean Gaussian noise applied to the 64 LIDAR dims only (obs indices 2:66),
  resampled per minibatch in `bc_trainer._get_batch`/`_train_step`, applied to inputs before
  the network (NOT to targets), and disabled at eval. loss_fn, optimizer, network, and
  dataset size unchanged (~10-line trainer addition; feasibility confirmed against
  `src/navigation/imitation/bc_trainer/bc_trainer.py`). Eval via the per-stream pil_control
  V5 eval config (`pil_mode=True`, k=0/66D), six-density sweep, determinism flags. 1+2 seed
  staging (§4.4): seed 1 first; launch seeds 2,3 unless seed-1 composite < 10%.
- **Expected outcome**: weighted composite **78.72 → ~82-85** (+3 to +6 pp over the
  `pil_control-B0` anchor), gain concentrated in the up-weighted OOD cells (δ=0.08/0.12/0.16);
  δ=0.01-0.04 within ~1-2 pp of anchor.
- **Expected falsification**: Hypothesis (training-time LIDAR obs-noise smooths the
  pil_control covariate-shift gap) is FALSIFIED if the seed-1 six-density weighted composite
  does not exceed the pil_control-B0 anchor (78.72) by ≥ 2 pp (i.e. lands ≤ ~80.7, within
  eval-determinism + single-seed noise).
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence in
  iteration_1.md): (1) LIDAR-only, noise added to LIDAR values not a new modality;
  (2) loco frozen, only the student net trains; (3) env fundamentals untouched, noise is
  dataset-side; (4) eval pipeline unchanged, noise training-only; (5) ~10k demo scale kept,
  in-loop augmentation adds no demos; (6) core MLP (512,256,128) unchanged, noise is
  input-side; (7) env Go1NavigationForestEnvV5; (8) no curriculum — `obs_noise_std` is a
  fixed constant across all training steps, no density/reward schedule.
- **Anchor reference**: `"pil_control-B0"` (d11 batch-1 grinds the assigned paradigm's
  batch-0 card; bar = pil_control anchor 78.72 weighted composite, per ADR 0009 / §12.7).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d11 has no prior batches) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | tuning / BC regularization | Add `obs_noise_std=0.05` LIDAR-input noise to the `pil_control-B0` BC recipe (single knob) to flatten the covariate-shift OOD gap; bar = pil_control-B0 anchor 78.72 | filled |
