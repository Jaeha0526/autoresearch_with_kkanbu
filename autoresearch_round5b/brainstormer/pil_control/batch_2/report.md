# Brainstormer Report — Stream `pil_control`, Batch 2

**Stream**: pil_control
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: pil_control / BC velocity -- **training-protocol fix** (matched-length / no-early-stop re-run of B1's IDENTICAL LIDAR-augmentation recipe; checkpoint selection by closed-loop composite). No new method, no architecture change.
- **Motivation**: B1 established beam-dropout(p=0.15)+jitter(sigma=0.025) on obs[2:66] as a REAL, mechanistically-confirmed input-noise regularizer of the LIDAR->velocity map (3-seed mean composite 81.11, +2.39pp over the 78.72 anchor), but clean-BC early-stopping (patience-20, val_split 0.001) truncated the noise-augmented runs ~62k steps short of the anchor's 133k. Result: FAVORABLE-but-INCONCLUSIVE -- the bootstrap CI lower bound (78.17) sits AT the anchor. B1's own mechanism analysis shows composite tracks training length / recovered LIDAR authority (corr(best_step,composite)=+0.758), NOT clean-val quality (corr=-0.433): a fixable training-protocol confound, not a ceiling. This slot converts FAVORABLE->CONFIRMED.
- **Concrete config**: Re-run B1's EXACT recipe, changing ONLY the training protocol.
  - Held identical to B1 (the load-bearing constraint): `main.py train pil-control` on `data/imitation/forest/v3_clean.hdf5` (== `v5_clean.hdf5[:, :66]`, k=0/66D, NO re-collection); network mlp `[512,256,128]` (action_size 3, 198915 params); `--learning-rate 1e-3 --lr-schedule cosine --warmup-steps 1000 --min-lr-ratio 0.01 --batch-size 1024`; pil_mode=True, env Go1NavigationForestEnvV5, action_history_len=0. Augmentation HELD FIXED (B1's bc_trainer LIDAR-aug hook): beam-dropout p=0.15 + additive Gaussian range-jitter sigma=0.025 on obs[2:66], minibatch-only, CONSTANT across all steps, OFF at eval; goal dims obs[0:2] and 3D velocity labels untouched.
  - PROTOCOL CHANGE (the only change): `--no-early-stopping`; fixed budget `--num-steps 175000` (within the websearch's 150-200k band; >= the anchor's 133k and >= B1 seed_3's 126.5k; cosine horizon = 175k so LR fully anneals by end -- a permitted optimization-side schedule, flagged as a noted secondary variable for the analyzer). `--checkpoint-freq 25000` -> periodic `{step}/` checkpoints at 25k/50k/75k/100k/125k/150k/175k (bc_trainer L811-815 saves these independent of the val-loss `best/`).
  - SELECTION/REPORTING: eval EVERY saved checkpoint per seed via `main.py evaluate src/navigation/configs/Go1NavigationForestEnvV5/pil_control/evaluation_config.py --checkpoint <ckpt> --output-dir <dir> --density-only` with determinism flags (`XLA_FLAGS=--xla_gpu_deterministic_ops=true`, `JAX_DEFAULT_MATMUL_PRECISION=highest`). Pick the highest closed-loop weighted-composite checkpoint per seed (report its step); aggregate the 3 per-seed composite-selected scores (mean + percentile bootstrap 95% CI, n_resamples=1000, per ADR 0003). The per-checkpoint sweep IS the OOD-vs-step curve B1 lacked. Seeds: 1, then 2, 3 (1+2 staging, §4.4).
- **Expected outcome**: 3-seed composite-selected weighted composite vs the 78.72 anchor. Matched-length training lifts the under-trained seeds 1,2 (82k/78.5k -> 175k) toward seed_3's 83.67 (seed_3 was already longest + best LIDAR authority); composite-based selection adds ~0.5-1.5pp over the val-loss `best/`. Expect 3-seed mean ~= **82-84** with the bootstrap CI lower bound ~= **80.5-82** -> clears the +2pp bar (80.72). OOD-vs-step curve: composite rises with step to a plateau near/after the anchor's 133k; d0.08/d0.12 keep improving with recovered LIDAR authority; d0.16 likely ~flat (separate geometric ceiling).
- **Expected falsification**: Hypothesis H (matched-length, no-early-stop training of B1's identical beam-dropout+jitter recipe, with checkpoint selection by the closed-loop 6-density composite, converts B1's FAVORABLE gain into a statistically robust improvement) is FALSIFIED if, on the 3-seed composite-selected runs, the **bootstrap 95% CI lower bound on the mean weighted composite does NOT clear 80.72** (+2pp over the 78.72 anchor) -- i.e. the gain remains statistically indistinguishable from the anchor despite matched-length training. The CI-lower-bound bar is the BINDING clause (not the mean alone), and must clear beyond the ~1.4pp determinism floor. Corollary non-confirmation: also a non-confirmation if the 3-seed mean < 80.72.
- **Immutables self-check**: pass -- all 8 §5 immutables respected. (1) LIDAR-only: augmentation acts on existing obs[2:66] beams, no new modality. (2) Locomotion frozen: BC trains only StudentPolicyNetwork; loco read-only at eval. (3) Env fundamentals fixed: V5 physics/30x30 room/obstacle-gen untouched; only trainer flags change. (4) Eval pipeline fixed: every per-checkpoint eval is the standard six-density sweep + fixed composite weighting (divisor 9.0); selection uses that same composite. (5) Data scale fixed: same canonical v3_clean.hdf5 (==v5_clean[:, :66]), NO re-collection / no 10x -- longer training changes steps, not dataset size. (6) Core MLP (512,256,128) immutable: network unchanged, 198915 params. (7) Env = Go1NavigationForestEnvV5, not V3/variant. (8) No curriculum: FIXED delta=0.04, augmentation strength CONSTANT (p=0.15, sigma=0.025) across all 175k steps -- NOT annealed; the longer fixed budget and cosine LR annealing are optimization-side schedules explicitly permitted by §5; the delta=0.16 anneal-down idea is DEFERRED to future, not in this config. Full positive-evidence trace in iteration_1.md §4.5.
- **Anchor reference**: null (pil_control is a paradigm stream; compared to its own `state/anchors/pil_control.json` = 78.72 per the design directive).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none -- B1 `reopen_candidate: false`; no prior skipped candidates) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable -- slot filled.

## Secondary / future direction (noted, NOT this slot)
B1 part-7's d0.16 lever: an augmentation-strength ANNEAL-DOWN arm (reduce dropout_p/jitter_sigma late in training) to recover LIDAR authority at the dense band, and/or proximity-gated speed-caution supervision. Deferred -- confirmation comes FIRST (recovered LIDAR authority from longer training may itself move d0.16), and an augmentation-strength schedule would need separate §5 justification.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | pil_control / BC velocity -- training-protocol fix | Re-run B1's identical beam-dropout+jitter recipe with `--no-early-stopping` to a fixed 175k budget, save checkpoints every 25k, and select/report by closed-loop 6-density composite (not val-loss) to convert FAVORABLE->CONFIRMED (CI-lower clears 80.72). | filled |
