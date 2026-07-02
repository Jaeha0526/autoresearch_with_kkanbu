# Autoresearch Round 5b — Progress Dashboard

*Last updated: 2026-07-02T02:38 PDT (2026-07-02T09:38:04Z)*

## Headline: round remains in the ACTIVE window. Champion remains **d07-B3 @ 90.96** (3-seed canonical, bootstrap CI [89.41, 92.44]), 9/11 streams ARC CLOSED/TERMINAL. **d11-B2's first seed-1 eval (`64704124`) COMPLETED at 86.83 but was ruled CONFOUNDED** (train/eval `max_velocity` vx mismatch: trained at 1.2, evaluated at 1.5) — experiment-debugger fixed `evaluation_config.py` (commit `42bb68934`, INFRA/build-omission, NOT ALGO) and relaunched seed-1 eval against the existing checkpoint (no retrain) as `64727672`, now **PENDING** with an unstable/volatile scheduler start estimate. **d10-B2's** seed-1 eval (`64704238`) remains **RUNNING**, now on its final density (6/6, `0.16`), Batch 7/10, ETA ≈2026-07-02T09:59Z. Neither B2 `seed_1/composite.json` exists yet (d11's INVALID 86.83 was written to the now-archived confounded run; d10's has not been written at all since the sweep is not done).

- **d07-B3 remains the round champion** — composite **90.96 ± 1.52** (bootstrap 95% CI [89.41, 92.44]), per-seed 90.33/93.06/89.50, all beating former champion privileged_rl-B2 (88.80, CI [87.22, 89.72]). Card `status`=complete, `reanalysis_progress`=complete — unchanged.
- **d11-B2 CONFOUND → INFRA fix → re-eval queued**: seed-1 eval `64704124` COMPLETED (elapsed 20733s ≈ 5h45m) with composite **86.83 (INVALID — do not use for the falsification/GO-HOLD decision)**. Root cause (advisor-confirmed, INFRA-classified): the card's lever lowers `max_velocity` vx 1.5→1.2 but this was applied only to `training_config.py`; `evaluation_config.py` was left at the champion's 1.5, so `evaluator.py` rescaled the policy's actions back up to a 1.5 vx ceiling at eval time — `commands.npy` confirms vx saturating at ±1.5, not ±1.2. This is a different (faster) controller than was trained, confounding the test of H. Fixed by setting `evaluation_config.py` vx 1.5→1.2 (byte-matching training) and archiving the confounded run to `d11/B2/eval/seed_1_INVALID_vx_mismatch_job64704124/`. The EXISTING checkpoint `000506880000` was re-evaluated (NO retrain) as job `64727672`, now **PENDING** (reason `Priority`, no node assigned). Card `job_ids.seed_1.eval_rerun`=`64727672` (new key); `debug_notes` now has 1 INFRA entry; `status` remains `running`; `5_actual_result` on disk still describes the INVALID 86.83 run pending the corrected composite.
- **d10-B2 eval** (`64704238`, RUNNING since 2026-07-01T21:20:16 PDT / 2026-07-02T04:20:16Z on `hpc-sm-03-09`, elapsed 19068s ≈ 5h18m at last sacct read): density sweep now on `Obstacle Intensity: 0.16` (6th/final of 6: 0.01→done, 0.02→done, 0.04→done, 0.08→done, 0.12→done, 0.16→in progress), currently `Batch 7/10` within that density (~56/60 total batches complete, ~93.7%). `.out` log mtime = 2026-07-02T09:36:15 UTC, within ~2 min of check time — actively writing, NOT hung. Extrapolating from batch-completion rate (339 s/batch observed): ETA ≈ 21 min more → full-sweep completion ≈ **2026-07-02T09:59Z**. `seed_1/composite.json` does NOT yet exist under `d10/B2/eval/seed_1/` (only per-density `metrics.json` for the 5 completed densities).
- **d11-B2 re-eval** (`64727672`, PENDING, reason `(Priority)`, no node assigned): two `squeue --start` reads 90s apart gave wildly different scheduler estimates (`2026-07-02T22:20:00` then `2026-07-02T15:30:00`) — this is a volatile backfill estimate, NOT a reliable ETA. No `.out`/`.err` log exists yet (job hasn't started). Once dispatched it should take roughly the same ~5-6h as the original run (existing checkpoint reused, no retrain).
- Neither running/queued job shows any sign of a hang: d10-B2 (5h18m) is well under the >6h "Unified `main.py evaluate --density-only`" inspect threshold; d11-B2's re-eval hasn't started (0 elapsed, nothing to flag).
- The lone `bash` job (`64700109`) remains CPU-only/no-GPU, confirmed irrelevant.

**Streams CLOSED/TERMINAL/ARC-CLOSED (9/11)**: pure_rl, privileged_rl, offline_rl, pil_control, pil_trajectory, d06, d07, d08, d09. **Active (2/11)**: d10 (B2 seed-1 train COMPLETED, eval RUNNING, density 6/6 batch 7/10, ETA ≈09:59Z), d11 (B2 seed-1 train COMPLETED, first eval CONFOUNDED/archived, INFRA-fixed, corrected re-eval PENDING with no reliable ETA). SLURM: 1 experiment job RUNNING (d10-B2 eval) + 1 experiment job PENDING (d11-B2 re-eval) + 1 irrelevant CPU-only bash.

---

## Stream-level state

| Stream | Stage | Batch | Best composite (mean ± CI) | Verdict |
|---|---|---|---|---|
| pure_rl | **TERMINAL** — B3 complete, mechanism analysis done, reward-shaping arm exhausted | 3 | B3 3-seed 85.63 ± 0.22; B2 3-seed 83.26 ± 0.92 | B3 FALSIFIED (misses 86.0 bar by 0.37); stream CLOSED |
| privileged_rl | **ARC CLOSED** — B2 3-seed canonical verdict | 2 | B2 3-seed 88.80, CI [87.22, 89.72] | **FORMER CHAMPION** (confirmed positive; beat B0 85.83 and B1 86.56) — superseded by d07-B3 (90.96); stream CLOSED |
| offline_rl | ARC CLOSED (5 batches, convergent negative) | 4 | B1 3-seed 63.39 ± 3.86 (BC ceiling ~62) | CLOSED |
| pil_control | STREAM TERMINAL (B2 complete) | 2 | B2 3-seed 83.69 (CI [83.06,84.67]) | TERMINAL |
| pil_trajectory | complete — mechanism-analyzer finished | 3 | B2 seed-1=66.17; B1 3-seed 53.54; B3 seed-1=8.06 (CRATER, final) | single-seed final (cratered); mechanism resolved; CLOSED |
| d06 | ARC CLOSED — B2 3-seed set complete, part 5+6+7 all written | 2 | B2 3-seed 83.00, CI [77.67, 86.17] (regression vs B1); B1 3-seed 85.33 ± 2.61 | 3-seed set FALSIFIED (CI-lower misses bar); recommendation TERMINAL (do not open B3) |
| d07 | **ARC CLOSED** — B3 3-seed canonical verdict written, mechanism analysis (parts 6/7) complete | 3 | **B3 3-seed 90.96 ± 1.52, CI [89.41, 92.44]** | 🏆 **ROUND CHAMPION** (beats former champion privileged_rl-B2 88.80 by bootstrap CI-lower test); stream CLOSED |
| d08 | ARC CLOSED (4 batches, global-attention architecture confirmed) | 4 | B4 3-seed 71.15 ± 10.22; best single-seed B1=66.89 | CLOSED |
| d09 | complete — TERMINAL (falsified); 3-seed paired final + mechanism analysis DONE | 2 | B2 3-seed paired B-A = +1.91 pp, CI[-1.33,+5.02] (spans 0, NOT significant) | 3-seed final, non-significant, stream CLOSED |
| d10 | running — B2 seed-1 train COMPLETED (100%, reward 263.63); eval **RUNNING** (`64704238`) since 2026-07-02T04:20:16Z on `hpc-sm-03-09`, density 6/6 (0.16, final), Batch 7/10, ETA ≈2026-07-02T09:59Z | 2 | B1 3-seed 84.96 ± 2.44 | Was targeting former champion (privileged_rl-B2 recipe); bar now the new champion 90.96 — flagged, card not modified |
| d11 | running — B2 seed-1 eval `64704124` COMPLETED but CONFOUNDED (vx mismatch, INVALID 86.83, archived); INFRA fix applied (commit `42bb68934`); corrected re-eval `64727672` **PENDING** (Priority, no node, unreliable scheduler ETA) | 2 | B1 3-seed 79.11 ± 1.03 | Was targeting former champion (privileged_rl-B2 recipe); bar now the new champion 90.96 — flagged, card not modified |

**ROUND CHAMPION: d07-B3 = 90.96, bootstrap CI [89.41, 92.44]** (APF strafe+brake expert DATA lever + lidar_attention arch, plain BC).
Beats the former confirmed champion **privileged_rl-B2 (88.80, CI [87.22, 89.72])** by the canonical strong test (challenger CI-lower 89.41 > champion mean 88.80 AND > champion CI-lower 87.22). Per-seed d07-B3: 90.33 / 93.06 / 89.50 — all three individually exceed 88.80. Honesty caveat carried in the card: the wide n=3 t-based CI-lower (86.34) does not clear 88.80; canonical reporting form is the bootstrap per ADR 0003. **d10-B2/d11-B2** (in-flight tuning arms of the *former* champion recipe) now face a materially higher bar than the one they were dispatched against — this is a flag for the orchestrator, not a card edit. Note: d11-B2's INVALID 86.83 was already below even the *former* champion's CI-lower (87.22), so the corrected re-eval (`64727672`) is the first CLEAN test of this lever's hypothesis.

---

## Stream: pure_rl

### Batch 0
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pure_rl-B0 | complete | (anchor/baseline, no verdict field) | — | none | 0/0 | done |

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pure_rl-B1 | complete | 81.91 | — | none | 1/2 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pure_rl-B2 | complete | 83.26 (3-seed) | — | none | 0/2 | done |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pure_rl-B3 | complete | 85.63 (3-seed, ± 0.22) | — | none | 0/2 | done — TERMINAL, stream closed |

## Stream: privileged_rl

### Batch 0
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| privileged_rl-B0 | complete | 85.83 (anchor) | — | none | 0/0 | done |

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| privileged_rl-B1 | complete | 86.56 (3-seed) | — | none | 1/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| privileged_rl-B2 | complete | 88.80, CI [87.22, 89.72] (3-seed) | — | none | 0/1 | done — **FORMER CHAMPION** (confirmed positive; superseded by d07-B3 90.96), ARC CLOSED |

## Stream: offline_rl

### Batch 0
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| offline_rl-B0 | complete | (anchor/baseline) | — | none | 0/0 | done |

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| offline_rl-B1 | complete | 63.39 (3-seed, ± 3.86) | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| offline_rl-B2 | complete | 61.28 | — | none | 1/0 | done |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| offline_rl-B3 | complete | 62.28 | — | none | 1/0 | done |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| offline_rl-B4 | complete | 54.33 | — | none | 0/0 | done — ARC CLOSED |

## Stream: pil_control

### Batch 0
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_control-B0 | complete | (anchor/baseline) | — | none | 0/0 | done |

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_control-B1 | complete | 81.11 | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_control-B2 | complete | 83.69 (3-seed, CI [83.06,84.67]) | — | none | 0/0 | done — TERMINAL |

## Stream: pil_trajectory

### Batch 0
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_trajectory-B0 | complete | (anchor/baseline) | — | none | 0/0 | done |

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_trajectory-B1 | complete | 53.54 (3-seed) | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_trajectory-B2 | complete | 66.17 (seed-1) | — | none | 1/0 | done |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| pil_trajectory-B3 | complete | 8.06 (seed-1, CRATER — single-seed final) | — | none | 0/0 | done — stream CLOSED |

## Stream: d06

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d06-B1 | complete | 85.33 (3-seed, ± 2.61) | — | none | 0/0 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d06-B2 | complete | 83.00, CI [77.67, 86.17] (3-seed: 85.17/77.67/86.17) | complete | all seed evals COMPLETED (`64678415`,`64682463`,`64682465`) | 0/1 | parts 5+6+7 all written — ARC CLOSED, recommendation TERMINAL (do not open d06-B3) |

## Stream: d07

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d07-B1 | complete | 73.96 | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d07-B2 | complete | 69.94 | — | none | 0/1 | done |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d07-B3 | **complete** | **90.96 ± 1.52, CI [89.41, 92.44]** (3-seed: 90.33/93.06/89.50) | **complete** — mechanism-analyzer parts 6/7 written | seed-1 eval `64689142`, seed-2 eval `64700384`, seed-3 eval `64700386` all COMPLETED | 0/1 | done — 🏆 **ROUND CHAMPION**; stream ARC CLOSED (9th of 11) |

## Stream: d08

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d08-B1 | complete | 66.89 | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d08-B2 | complete | 72.33 | — | none | 0/0 | done |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d08-B3 | complete | 60.39 | — | none | 0/0 | done |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d08-B4 | complete | 71.15 (3-seed, ± 10.22) | — | none | 0/0 | done — ARC CLOSED |

## Stream: d09

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d09-B1 | complete | (paired A/B, see B2 for 3-seed final) | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d09-B2 | complete | 3-seed paired B-A = +1.91pp, CI[-1.33,+5.02] (not significant) | — | none | 0/0 | done — falsified, stream CLOSED |

## Stream: d10

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d10-B1 | complete | 84.96 (3-seed, ± 2.44) | — | none | 1/2 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d10-B2 | running | pending (no `seed_1/composite.json` yet) | — | train seed-1 `64704237` COMPLETED (100%, 6563s on nvidia_h200); eval seed-1 `64704238` **RUNNING** since 2026-07-01T21:20:16 PDT (2026-07-02T04:20:16Z) on `hpc-sm-03-09`, elapsed ~5h18m | 0/0 | train finished: final reward 263.63, best ckpt 266.56 @190.08M. Eval: log fresh (mtime 2026-07-02T09:36:15Z, ~2min stale at check); currently `Obstacle Intensity: 0.16` (density 6/6, FINAL), `Batch 7/10` within that density (~560/600 episodes, ~93.7%); ETA ≈21min more (finish ≈2026-07-02T09:59Z). Targeting the *former* champion recipe — bar now 90.96, not 88.80 |

## Stream: d11

### Batch 1
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d11-B1 | complete | 79.11 (3-seed, ± 1.03) | — | none | 0/1 | done |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA debug | Progress |
|---|---|---|---|---|---|---|
| d11-B2 | running | 86.83 (seed-1) — **INVALID, CONFOUNDED** (see notes); corrected re-eval pending | — | train seed-1 `64704121` COMPLETED (100%, 6561s on nvidia_h200); eval seed-1 `64704124` **COMPLETED** (elapsed 20733s≈5h45m) but CONFOUNDED (vx train/eval mismatch), archived to `eval/seed_1_INVALID_vx_mismatch_job64704124/`; corrected re-eval `64727672` **PENDING** (reason Priority, no node, unreliable scheduler estimate) | 1 (INFRA, commit `42bb68934`)/0 | train finished: final reward 256.63, best ckpt 273.77 @380.16M. Eval CONFOUND: `evaluation_config.py` max_velocity vx left at champion's 1.5 while training used the card's 1.2 lever — `commands.npy` confirms vx saturating ±1.5 not ±1.2. Fixed (INFRA, no retrain) and existing checkpoint `000506880000` re-queued for eval. Targeting the *former* champion recipe — bar now 90.96, not 88.80; the INVALID 86.83 was already below even the former champion's CI-lower (87.22) |

---

## Summary

- Total experiments across all streams: 34 cards
- Completed (status=complete): 32 (unchanged this tick)
- Running (status=running): 2 stream-batches (d10-B2, d11-B2)
- SLURM-active jobs: 1 experiment job RUNNING (d10-B2 eval `64704238`) + 1 experiment job PENDING (d11-B2 re-eval `64727672`) + 1 irrelevant CPU-only bash (`64700109`)
- **Round champion: d07-B3 = 90.96, bootstrap CI [89.41, 92.44]** (3-seed canonical; supersedes former champion privileged_rl-B2 88.80, CI [87.22, 89.72])
- Skipped (reopen candidates): 0
- Active streams (not yet CLOSED/TERMINAL/ARC-CLOSED): 2/11 (d10, d11)
- 3-seed re-aggregated cards: 17 (pure_rl-B2/B3, privileged_rl-B1/B2, offline_rl-B1, pil_control-B2, pil_trajectory-B1, d06-B1/B2, d07-B3, d08-B4, d09-B1/B2, d10-B1, d11-B1) — unchanged this tick
- Active SLURM jobs: 1 running + 1 pending (experiment) + 1 unrelated CPU-only interactive job
- **Next expected event**: d10-B2 eval `64704238` finishes its 6-density sweep first, ETA ≈2026-07-02T09:59Z (final density 0.16, Batch 7/10 now); no `seed_1/composite.json` exists yet for either stream's B2. d11-B2's re-eval `64727672` is queued with no reliable dispatch-time estimate (scheduler's `squeue --start` value swung by ~7h between two reads 90s apart) — will take ~5-6h to run once it starts (no retrain, existing checkpoint).
