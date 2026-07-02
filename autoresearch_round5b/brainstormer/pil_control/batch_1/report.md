# Brainstormer Report — Stream `pil_control`, Batch 1

**Stream**: pil_control
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a

## Slot
- **Category**: pil_control / BC velocity + training-time LIDAR augmentation (data-side robustness, no architecture change)
- **Motivation**: B0's only weighted-composite headroom is dense-density OOD collapse (anchor per-density 0.08:83 → 0.12:70 → 0.16:62 vs saturated 92–99 in-distribution) — textbook BC covariate shift on LIDAR states denser than the δ=0.04 demos. The websearch ranks training-time LIDAR augmentation as the cheapest, §5-clean, highest risk/reward single lever. Applied as a single attributable mutation of the B0 recipe.
- **Concrete config**: Mutate the B0 recipe (`experiment_cards/pil_control/batch_0/B0.json` `recipe`). KEEP IDENTICAL: algorithm=bc, pil_mode=true, env=Go1NavigationForestEnvV5, action_history_len=0 (obs_dim=66), network MLP [512,256,128] + LIDAR attention aux head, lr=1e-3, lr_schedule=cosine, warmup_steps=1000, min_lr_ratio=0.01, batch_size=1024, early_stopping_enabled=true, dataset=`data/imitation/forest/v5_clean.hdf5[:, :66]` (k=0 slice, no re-collection). ADD ONE THING — on-the-fly training-time LIDAR augmentation on obs[2:66] (the 64 beams) in the BC trainer minibatch path: (a) beam dropout p=0.15 (dropped beams set to no-return/max-range sentinel), (b) additive Gaussian range jitter σ=0.025 of normalized range. Inputs only; goal dims obs[0:2] and 3D velocity labels untouched; augmentation OFF at eval. CHANGE seed to protocol seeds (1, then 2,3). Implementation: ~15-line hook in `src/navigation/imitation/bc_trainer/bc_trainer.py`; no network-class change. Eval: `python src/navigation/main.py evaluate src/navigation/configs/Go1NavigationForestEnvV5/pil_control/evaluation_config.py --checkpoint <ckpt> --output-dir <dir> --density-only` with det flags.
- **Expected outcome**: weighted composite rises (weights 1.5/2.0/2.5 on δ=0.08/0.12/0.16 make dense-density gains dominate). Expect δ≥0.08 success +3–8pp each with in-distribution held → composite 78.72 → ~82–85 (Δ ≈ +3–6).
- **Expected falsification**: Hypothesis H (LIDAR beam-dropout+jitter augmentation reduces BC dense-density covariate-shift collapse) is FALSIFIED if the 1+2-seed mean weighted composite does not improve by ≥ +2pp over the 78.72 anchor (beyond the ~1.4pp determinism floor) at matched k=0/66D.
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only: perturbs existing beams only, no new modality. (2) Locomotion frozen: BC trains nav policy only, loco checkpoint read-only. (3) Env fundamentals fixed: perturbs recorded sensor reading post-generation; obstacles still δ=0.04. (4) Eval pipeline fixed: six-density sweep + fixed weights, augmentation off at eval. (5) Data scale fixed: same ~10k v5_clean trajectories, no new demos / no 10×. (6) Core MLP immutable: data-side change, attention aux head carried unchanged. (7) Env Go1NavigationForestEnvV5: unchanged. (8) No curriculum: augmentation magnitudes fixed for whole run, training density δ=0.04 fixed throughout — input-noise regularizer, not curriculum.
- **Anchor reference**: null (paradigm stream; scored against its own anchor `state/anchors/pil_control.json` = composite 78.72, single_seed, obs_dim=66)
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| none (B0 reopen_candidate=false) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | BC velocity + LIDAR augmentation | Add on-the-fly beam-dropout(p=0.15)+range-jitter(σ=0.025) to the LIDAR slice of the B0 BC recipe to kill dense-density OOD collapse | filled |
