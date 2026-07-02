# Autoresearch Round 5a — Progress Dashboard

*Last updated: 2026-07-02T16:41:22Z (fs-relative epoch + direct sacct queries; SLURM Elapsed authoritative. Note: SLURM Start/End timestamps on this cluster are recorded in local time, ~7h behind `date -u`'s UTC — reconciled by cross-checking elapsed-time deltas, not by trusting absolute Start/End strings at face value.)*

> **Anchor rule**: B0 composites below use weighted values from `state/anchors/{stream}.json`, NOT the inflated unweighted card-display values.
> Canonical weighted anchors: pure_rl=83.0, privileged_rl=85.83, offline_rl=62.98, pil_control=78.72, pil_trajectory=63.39.

> **HEADLINE THIS TICK — offline_rl-B3 seed_3 eval reached 24/24; card advanced to `analyzing`/`turn_2`.** The last outstanding task (64700344_1, beta_3.0) COMPLETED (elapsed 09:11:15, exit 0:0) — its extended runtime over the last two ticks was genuinely just a slow-but-healthy final density, not a hang. All 4 seed_3 eval tasks are now COMPLETE, giving the full 3-seed × 4-beta × 6-density grid (72/72 density metrics, mtime-verified fresh). The card's `5_actual_result` is now populated with the full 3-seed reward-temperature-sweep analysis: **best arm β=6.0, 3-seed composite 63.33 [60.28, 68.72]** — Δ = **+0.35pp vs own-stream anchor (62.98)**, statistically indistinguishable (best-arm mean sits inside the anchor CI). **FALSIFIED (confirmed at 3 seeds)**: best 3-seed d0.16 success = 36.3% < the +5pp lift bar (40.0%); all 4 β arms fail the lift leg. Card `status` transitioned `running` → `analyzing`, `reanalysis_progress` → `turn_2` — a 3-seed re-analyzer and a mechanism-analyzer subagent both ran this tick (transcripts archived to `subagent_transcripts/offline_rl/B3/`). **Not yet TERMINAL** (mechanism-analysis still in progress) — will become the 8th terminal stream once that completes. Its successor offline_rl-B4 remains HELD per wind-down policy (expected, not a gap).

> **d07-B4 seed_2 grid: 37/72 → progressing further, 5/12 tasks now COMPLETED** (indices 0-4, up from 3/12 indices 0-2) — 5 arms now have full composite.json (tau_1.0×dmax_0.075/0.15/0.30, tau_1.5×dmax_0.075/0.15 roughly — see per-arm table). 5/12 RUNNING (indices 5-9; two of these, indices 8-9, just started ~15min ago), 2/12 PENDING (indices 10-11, tau_2.5 tail arms). seed_1 unchanged 72/72 (TERMINAL-grid). seed_3 grid (64717461) still 0/72, 100% PENDING.

> **d06-B3: seed3 eval 4/6 → 5/6 densities** (elapsed 4:29:26 → 5:25:20), now on its final density (0.16), actively writing (log tail confirms live step counter). seed2 eval remains COMPLETE (6/6 + composite.json, unchanged from last tick).

> **Unchanged, fully queue-blocked (pure cluster congestion, 0 metrics on disk beyond what's noted above, no infra failures)**: pure_rl-B3 (sysid 64720604, Priority, Start=Unknown, 0:00 elapsed — still has not started), privileged_rl-B3 (both seed2 eval 64714131 + seed3 eval 64714133 still PENDING(Priority); both trainings COMPLETE), pil_control-B4 (collect array 64728624-25 still PENDING(Priority), 0 output), d08-B3 (entire chain), d09-B6 (entire 5-arm chain), d10-B5 (train×4 + eval×4), d11-B5 (calibrate→grid→mechanism chain), pil_trajectory-B5 (seed-1 chain 64728329-35). Full `sacct` scan since last tick's cutoff (08:35 PDT / 15:35 UTC) found **zero FAILED/TIMEOUT/CANCELLED entries** — only COMPLETED/RUNNING/PENDING. Full `squeue` scan found **zero `DependencyNeverSatisfied`** reasons (all PENDING jobs show `Priority` or `Dependency` — normal queueing, not stuck).

> **Confirmed terminal (7/11, unchanged this tick)**: **d07-B3** (3-seed champion, mechanism-analyzed). **d10-B4** (mechanism-analyzed: correction-depth fails via a coverage gap). **d08-B2** (mechanism-analyzed: InfoNCE aux preserved clearance info but destroyed the input→action modulation). **d09-B5** (single-seed final, FALSIFIED copycat mechanism). **d11-B4** (3-seed canonical gate_0.4 = 87.70 ± 0.11, flat-null confirmed). **pil_trajectory-B4** (3-seed FALSIFIED Focal-R, mechanism-analyzed: wrong supervision target). **pil_control-B3** (status `complete`, reanalysis `complete`, mechanism-analyzed) — stream advanced to B4 (fully submitted, queue-blocked). **offline_rl-B3 is now the leading edge toward an 8th** (3-seed FALSIFIED confirmed, mechanism-analysis in progress this tick).

---

## Stream-level state

| Stream | Stage | Batch | Best composite (mean ± CI) | vs anchor |
|---|---|---|---|---|
| pure_rl | running — sysid (64720604) still PENDING(Priority), unchanged, Start=Unknown; m-arm train chain PENDING(Dependency). | 3 | 85.33 ± 1.06 (B2, k=0.6) | +2.33 vs 83.0 |
| privileged_rl | running — all 3 cd arms COMPLETE (unchanged): cd_0.5=84.83, cd_0.8=85.72, cd_1.64=**89.67 (best)**. Both trainings COMPLETE; seed2 eval (64714131) AND seed3 eval (64714133) both still PENDING(Priority), unchanged. | 3 | 89.67 (B3, cd_1.64, single-seed, provisional) | +3.84 vs 85.83 |
| offline_rl | **analyzing (turn_2)** — seed_1 FALSIFIED (best β=10, 62.22); seed2 eval COMPLETE (24/24); **seed3 eval now COMPLETE (24/24)** — full 3-seed grid landed. **3-seed FALSIFIED confirmed**: best β=6.0 = 63.33 [60.28,68.72], Δ+0.35pp vs anchor (flat-at-anchor). Mechanism-analyzer running. | 3 | **63.33 [60.28, 68.72]** (B3, β=6.0, 3-seed FINAL, FALSIFIED) | +0.35 vs 62.98 |
| pil_control | **B3 `complete` (unchanged this tick)**: categorical **85.87 ± CI[85.72,86.06]** vs MSE 81.33 ± CI[80.83,82.22]; head-to-head **+4.54pp [3.83,5.00], NOT FALSIFIED**. B4 still queue-blocked (64728624-25 PENDING). | 4 | **85.87 ± CI[85.72,86.06]** (B3, categorical, 3-seed FINAL) | +7.15 vs 78.72 |
| pil_trajectory | B4 TERMINAL (unchanged): 3-seed FALSIFIED (Focal-R monotone-DOWN, best gamma_0=78.11±1.14 ≈ B3 78.48). B5 seed-1 chain still 100% PENDING(Priority/Dependency), unchanged. | 5 | 78.48 ± 0.92 (B3, NUDGE) | +15.09 vs 63.39 |
| d06 | B3 all 3 k-arms 6/6 COMPLETE. FALSIFIED: monotone crater k_0.5=63.72, k_2=20.94, k_8=4.89, all far below B2's 85.61. seed2 eval COMPLETE (unchanged); **seed3 eval 4/6 → 5/6 densities**, on final density. | 3 | 85.61 ± 1.64 (B2, coeff_2.0) | N/A |
| d07 | B3 TERMINAL/COMPLETE — 3-seed champion confirmed: tau_1.5 = 92.43 ± 0.69. B4 seed-1 12-cell grid complete (unchanged); **seed_2 grid: 32/72 → 37/72+ cells, 3/12 → 5/12 tasks COMPLETED**, 5/12 running (2 newly started), 2/12 pending (down from 4); seed_3 still 0/72. | 4 | **92.43 ± 0.69 (B3, tau_1.5) — CROSS-STREAM CHAMPION**; B4 single-seed grid-validated challengers up to 95.17, seed_2/3 confirmation still in flight | N/A |
| d08 | TERMINAL (B2, mechanism-analyzed turn_2 complete). d08-B3 (`running`): full job chain still 100% PENDING, unchanged, 0 outputs on disk. | 2/3 | 83.56 (B2, none/bc_val, single-seed, provisional) | N/A |
| d09 | TERMINAL (B5, mechanism-analyzed, single-seed final): FALSIFIED — copycat mechanism. B6 (5-arm decoupling ablation) `running`, full chain still 100% PENDING, unchanged. | 5/6 | off=34.9999, dart=80.6667, on=62.28 (all single-seed, B5 FINAL/TERMINAL) | N/A |
| d10 | TERMINAL (B4, mechanism-analyzed). rounds_16 3-seed mean ≈88.48, confirmed NOT a champion beat. d10-B5 (`running`): train×4 + eval×4 still 100% PENDING, unchanged. | 4/5 | rounds_16 3-seed mean ≈**88.48** — confirmed **~3.95pp below the 92.43 bar** | N/A |
| d11 | TERMINAL (B4, mechanism-analyzed): 3-seed canonical composite gate_0.4 (best) = **87.70 ± 0.11**. B5 (full-velocity CBF-QP reroute) `running`, chain still 100% PENDING, unchanged. | 4/5 | 87.70 ± 0.11 (B4, gate_0.4, 3-seed FINAL/TERMINAL) — no longer cross-stream champion contender | N/A |

**Cross-stream champion (CONFIRMED, 3-seed + mechanism-analyzed, unchanged this tick)**:
1. **d07-B3 tau_1.5: 92.43 ± 0.69 (CI [91.89, 93.28])**. Clean displacement of prior co-leaders (no CI overlap): +4.47pp / +3.00pp-gap vs d11-B2 (87.96); +5.15pp / +3.89pp-gap vs d07-B1 armA (87.28). Tau curve has a clean interior peak at 1.5 (tau_off 87.54 → tau_0.5 69.61 → tau_1.0 88.30 → **tau_1.5 92.43** → tau_2.5 90.28, all CIs non-overlapping). Mechanism: per-episode-verified reactive collision-cone brake operating point (τ = firing-duty-cycle gate, Δmax=0.15 frozen decel-cap); 2-sided failure (low-τ over-fires and throttles dodges, high-τ under-covers the tail); peak fires ~14% of steps.

**Prior co-leaders (superseded, still 3-seed confirmed, kept for reference)**:
- d11-B2 beta_0.5: 87.96 ± 0.83 (CI [87.22, 88.89])
- d07-B1 armA: 87.28 ± 0.56 (CI [86.89, 88.00])

**⚠ Single-seed challengers exceeding the champion — GRID-VALIDATED, seed-1 grid FULLY COMPLETE**:
- tau_1.0/dmax_0.60 = **95.17** (+2.74pp vs champion 3-seed mean; +1.89pp vs champion seed_1 raw, fair single-seed comparison)
- tau_1.0/dmax_0.30 = **94.89**
- idx-5 self-consistency gate PASSED: τ=1.5/Δmax=0.15 cell landed at 93.278 — exact bit-reproduction of d07-B3 seed_1's own tau_1.5 raw value (93.28), confirming the eval-time grid's checkpoint-restore + harness wiring is correct.
- τ=2.5 row fully landed: 88.78/89.67/90.11/89.06 — all below the champion, confirming no further upside beyond the τ=1.0/τ=1.5 rows.
- **3-seed re-confirmation in flight**: seed_2 grid 5/12 tasks complete + 5/12 running (2 newly started), 2/12 pending; seed_3 grid 0/12 started.

**3-seed-confirmed challengers, RULED OUT (no champion threat)**:
- d10-B4 rounds_16 = 89.56/90.39/85.50 (mean ≈88.48) — confirmed **~3.95pp below** the 92.43 bar. Stream TERMINAL.
- **d11-B4 gate_0.4 = 87.70 ± 0.11** (3-seed canonical, FINAL) — no lift vs B2 anchor (87.96), flat-null confirmed with 3-seed statistical backing. Stream TERMINAL.

**Below-champion but statistically clean win**:
- **pil_control-B3 categorical = 85.87 ± CI[85.72,86.06]** (3-seed FINAL) — well below the 92.43 champion (context only, different stream/paradigm), but a clean, non-overlapping, significant +4.54pp win over its own matched-protocol MSE baseline. Round's best imitation-stream lift.

**8th-terminal-in-progress**:
- **offline_rl-B3 = 63.33 [60.28, 68.72]** (β=6.0, 3-seed FINAL). FALSIFIED (best d0.16=36.3% < 40.0% bar; all 4 β arms fail the lift leg). Δ+0.35pp vs own anchor (flat-at-anchor). Mechanism-analyzer in progress this tick — will be the 8th TERMINAL stream once complete.

**Active thread to extend champion**: d07-B4's eval-time (τ×Δmax) 2D grid on the FROZEN d07-B3 champion checkpoint — self-consistency gate PASSED, full seed-1 12-cell grid complete and internally coherent. The two τ=1.0 high-Δmax cells (94.89, 95.17) remain the only cells exceeding the champion. Seed_2 (5/12 done) / seed_3 (0/12) grids still filling toward 3-seed confirmation.

**Newly-materialized this tick**: offline_rl-B3 seed3 eval reached 24/24 — full 3-seed grid landed, card advanced `running`→`analyzing`/turn_2, FALSIFIED confirmed at 3 seeds (best β=6.0=63.33, Δ+0.35pp). d07-B4 seed_2 grid 3/12→5/12 tasks COMPLETED (2 new tasks also started). d06-B3 seed3 eval 4/6→5/6 densities. pure_rl-B3, privileged_rl-B3, pil_control-B4, d08-B3, d09-B6, d10-B5, d11-B5, pil_trajectory-B5 all unchanged/queue-blocked.

**Falsified / no champion threat (final verdicts unless noted)**: d06-B3 (monotone crater with k, best k_0.5=63.72 << B2 85.61; seed2 confirmation complete, seed3 5/6); pil_trajectory-B4 Focal-R (3-seed FALSIFIED, TERMINAL, best gamma_0=78.11±1.14 ≈ B3, wrong supervision target); **offline_rl-B3 4-beta sweep (3-SEED FALSIFIED CONFIRMED, best β=6.0=63.33, Δ+0.35pp flat-at-anchor)**; d09-B5 copycat-synthesis-operator (FINAL, TERMINAL); d11-B4 gate sweep (FINAL, TERMINAL, 3-seed confirmed); d08-B2 InfoNCE aux (TERMINAL); d10-B4 correction-depth (TERMINAL).

---

## Stream: pure_rl

### Batch 0
| Card | Status | Composite (weighted) | Reanalysis | Notes |
|---|---|---|---|---|
| pure_rl-B0 | complete | 83.0 (anchor) | — | weighted from state/anchors/pure_rl.json |

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pure_rl-B1 | complete | 83.44 ± 1.47 (3-seed, CI [81.83, 84.78]) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pure_rl-B2 | complete | **85.33 ± 1.06** (3-seed, k=0.6) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| pure_rl-B3 | running | — | — | sysid 64720604 still PENDING(Priority), Start=Unknown, unchanged; m-arm train chain PENDING(Dependency); dependent evals PENDING(Dependency) | 0/1 (INFRA, resolved) | No progress this tick — sysid still 0:00 elapsed, purely queue-priority-blocked. 0 metrics.json on disk. |

---

## Stream: privileged_rl

### Batch 0
| Card | Status | Composite (weighted) | Reanalysis |
|---|---|---|---|
| privileged_rl-B0 | complete | 85.83 (anchor) | — |

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| privileged_rl-B1 | complete | 86.65 ± 2.00 (3-seed) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| privileged_rl-B2 | complete | **87.09 ± 1.94** (3-seed, k=0.3) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| privileged_rl-B3 | running | **all 3 cd arms COMPLETE (unchanged)**: cd_0.5=84.83, cd_0.8=85.72, **cd_1.64=89.67 (best, +2.58 vs B2 anchor 87.09)** | — | seed_1 all COMPLETED; both seed2 (64714130) and seed3 (64714132) trainings COMPLETE. **seed2 eval (64714131) AND seed3 eval (64714133) both still PENDING(Priority), unchanged** — compute done, purely queue-blocked. | 0/0 | No change this tick; awaiting scheduler. |

---

## Stream: offline_rl

### Batch 0
| Card | Status | Composite (weighted) | Reanalysis |
|---|---|---|---|
| offline_rl-B0 | complete | 62.98 (anchor) | — |

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| offline_rl-B1 | complete | 61.46 ± 3.81 (3-seed, CI [58.83, 66.4]) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| offline_rl-B2 | complete | **65.78 ± ~2.5** (3-seed, c_reward=100) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| offline_rl-B3 | **analyzing (turn_2)** | **3-SEED FALSIFIED, CONFIRMED**: β=1.0→63.00, β=3.0→59.98, **β=6.0→63.33 (best)**, β=10.0→61.63. Non-monotonic, flat 60-63 band, all CIs overlap. Δ = **+0.35pp vs anchor (62.98)** — inside anchor CI, NOT an improvement. | turn_2 — 3-seed re-analyzer COMPLETE this tick; mechanism-analyzer now running (transcripts archived to `subagent_transcripts/offline_rl/B3/`) | **all 6 arrays (3 seeds × train+eval) COMPLETED**, last task (64700344_1, beta_3.0 seed3) finished this tick at 09:11:15 elapsed, exit 0:0 | 0/0 | **24/24 seed_3 density metrics landed — full 72/72 grid across all 3 seeds.** FALSIFIED (best d0.16=36.3% < 40.0% bar). Will become 8th TERMINAL once mechanism-analysis completes. |

---

## Stream: pil_control

### Batch 0
| Card | Status | Composite (weighted) | Reanalysis |
|---|---|---|---|
| pil_control-B0 | complete | 78.72 (anchor) | — |

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pil_control-B1 | complete | **79.96 ± 2.47** (3-seed) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pil_control-B2 | complete | 79.13 ± 1.17 (3-seed, CCIL+DART, CI [78.33, 80.67]) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| pil_control-B3 | complete | **3-SEED FINAL, NOT FALSIFIED**: categorical **85.87 ± CI[85.72,86.06]** (per-seed 85.72/86.06/85.83) vs MSE **81.33 ± CI[80.83,82.22]** (per-seed 80.94/82.22/80.83). Head-to-head paired Δ = **+4.54pp [3.83,5.00]**, non-overlapping CIs, significant. vs anchor (78.72) → +7.15; vs B1 (79.96) → +5.91; vs B2/CCIL (79.13) → +6.74. | complete — 3-seed re-analyzer + mechanism-analyzer both ran. Mechanism: gain ~78% collision-reduction + ~22% timeout-reduction at δ0.16 (broader than card's timeout-only hypothesis); |vyaw|_active=0.516 (cat) vs 0.444 (mse), bimodal ±0.75 commits confirmed, zero adjacent-bin chatter (churn 0.1056 raw=adjacency-collapsed). | all 9 jobs (s1 3 + s2 3 + s3 3) COMPLETED exit 0:0. | 0/1 (INFRA, resolution=no_fix_needed) | **DONE.** Stream advanced to B4. |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | Progress |
|---|---|---|---|---|---|
| pil_control-B4 | `running` (unchanged) | — | — | collect array (64728624_[0-5]) + analyze (64728625, Dependency), both still PENDING(Priority), unchanged | Recipe: persist per-timestep pre-softmax vyaw logits on the 3 FROZEN B3 categorical seeds (no retrain) + one decode arm. 0 output files, still queue-blocked. |

---

## Stream: pil_trajectory

### Batch 0
| Card | Status | Composite (weighted) | Reanalysis |
|---|---|---|---|
| pil_trajectory-B0 | complete | 63.39 (anchor) | — |

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pil_trajectory-B1 | complete | 63.54 ± 1.50 (3-seed) | 3seed_finalized_mechanism_confirmed |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pil_trajectory-B2 | complete | eval-only config sweep (7 configs on frozen B0 ckpt) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| pil_trajectory-B3 | complete | **78.48 ± 0.92** (3-seed, NUDGE arm; CI ~[77.56, 79.40]) | complete |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| pil_trajectory-B4 | complete (TERMINAL) | **3-SEED COMPLETE, FALSIFIED**: seed_1 baseline=74.39, gamma_0=76.94, gamma_0.5=76.67, gamma_1.0=75.33, gamma_2.0=73.11 (monotone-DOWN); seed_2 replicates shape (gamma_0=78.17 best); seed_3 complete — 3-seed re-analyzed, best gamma_0=78.11±1.14 ≈ B3 78.48. | complete (mechanism-analyzed, FINAL) — mechanism: reweighting the wrong/arbitrary supervision target (clearance target 88% learnable from input; expert lateral correction only 50.8%=chance-correlated with clearance) | all training + eval arrays COMPLETED (24/24 all 3 seeds). No jobs remain in queue. | 0/0 | **TERMINAL.** Stream advanced to B5. |

### Batch 5
| Card | Status | Composite | Reanalysis | SLURM | Progress |
|---|---|---|---|---|---|
| pil_trajectory-B5 | running (unchanged) | — | — | seed-1 chain (64728329-35: label_diag + A0-expert-control=B3 + A1-clearance-relabel-SHIPPABLE + A2-inference-reroute-DIAGNOSTIC-CEILING), all still PENDING(Priority/Dependency), unchanged | 3-arm RELABEL to a derived clearance-optimal target (Naive-Valley-Path from canonical LIDAR); code-reviewed PASS (6/0); nothing on disk yet. |

---

## Stream: d06

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d06-B1 | complete | (corrected 3-seed, eval-scaling bug fixed) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d06-B2 | complete | **85.61 ± 1.64** (3-seed, coeff_2.0) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d06-B3 | running | k_0.5=63.72, k_2=20.94, k_8=4.89 (FALSIFIED — monotone crater, informal) | — | all 3 seed_1 evals COMPLETED; seed2 train and seed3 train COMPLETED. seed2 eval (64703852) COMPLETE (6/6 densities + composite.json, unchanged). **seed3 eval (64703854) RUNNING, 4:29:26 → 5:25:20 elapsed, 4/6 → 5/6 densities landed**, now on final density (0.16). | 0/0 | seed2 fully landed; seed3 one density from complete. |

---

## Stream: d07

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d07-B1 | complete | 87.28 ± 0.56 (3-seed, armA; CI [86.89, 88.00]) — superseded co-leader | 3seed_complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d07-B2 | complete | (3-seed re-agg, in_family vs holdout) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d07-B3 | **complete (TERMINAL)** | **tau_1.5 = 92.43 ± 0.69 (CI [91.89, 93.28]) — CROSS-STREAM CHAMPION.** Full tau curve (3-seed): tau_off=87.54, tau_0.5=69.61, tau_1.0=88.30, **tau_1.5=92.43**, tau_2.5=90.28 (clean interior peak) | complete (mechanism-analyzer a1dc0f2d COMPLETE) | all arrays COMPLETED | 0/2 (INFRA, both resolved) | **TERMINAL.** Mechanism confirmed: reactive collision-cone brake operating point; peak fires ~14% of steps. |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d07-B4 | running | **seed-1 τ×Δmax 12-cell grid FULLY COMPLETE (12/12, unchanged)**: τ=1.0 → 81.28/88.83/**94.89**/**95.17**; τ=1.5 → 89.83/**93.28(gate)**/94.89/94.50; τ=2.5 → 88.78/89.67/90.11/89.06. | — | seed-1 array COMPLETE (unchanged). **seed_2 grid (64717460): 5/12 tasks COMPLETED (indices 0-4, 6:19-9:19h elapsed each), 5/12 RUNNING (indices 5-9; two, indices 8-9, newly started ~15min ago), 2/12 PENDING (indices 10-11).** 5 arms now have full composite.json (up from 3). seed_3 grid (64717461) still 0/12 PENDING. | 0/0 | Seed_2 grid progressing normally; seed_3 not yet started. |

---

## Stream: d08

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d08-B1 | complete | 83.06 (single-seed, noaux) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d08-B2 | **complete (TERMINAL)** — mechanism-analyzed (turn_2 complete) | **all 6/6 arm×selector composites complete**: none/bc_val=**83.56 (best)**, none/clearance_probe=56.83, clearance/bc_val=51.67, clearance/clearance_probe=32.56, count/bc_val=34.89, count/clearance_probe=15.56 | complete | all arrays COMPLETED; probe still PENDING(Priority) (informational, non-blocking) | 0/0 | **TERMINAL**: InfoNCE aux preserved clearance info but destroyed the input→action modulation. |

### Batch 3
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d08-B3 | running (unchanged) | — | — | full job chain submitted: bank (64720009), train/select/eval array (64720010-12), probe (64720013) — ALL still PENDING(Priority/Dependency), unchanged | 0/0 | Bank job itself still Priority-queued; nothing on disk yet. |

---

## Stream: d09

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d09-B1 | complete | ON=46.1, OFF=77.6 (single-seed) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d09-B2 | complete | best db=0.8 → 77.06 (single-seed) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d09-B3 | complete | arm_on FALSIFIED; single-seed terminal | complete |

### Batch 4
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d09-B4 | complete | 3-arm DART comparison, single-seed | complete |

### Batch 5
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d09-B5 | complete (TERMINAL) | **off = 34.9999** (weighted, single-seed, 6/6); **dart = 80.6667**; **on = 62.28** (6/6). All 3 arms fully COMPLETE. FALSIFIED — copycat mechanism (history-preserving commit-to-manifold). | complete (mechanism-analyzed, FINAL) | evals: off/dart/on all COMPLETED. gate (64684612) COMPLETED. No jobs remain in queue for d09-B5. | 0/0 | **TERMINAL.** d09 is a paradigm_discovery_stream (project.yaml) — single-seed final permitted on falsification. |

### Batch 6
| Card | Status | Composite | Reanalysis | SLURM | Progress |
|---|---|---|---|---|---|
| d09-B6 | running (unchanged) | — | — | full 5-arm decoupling ablation chain submitted: synth (64727866), train×5 (64727867-71), eval×5 (64727872-76), select-gate (64727877) — ALL still PENDING(Priority/Dependency), unchanged | 5-arm jacobian-distance-invariance decoupling ablation on the k=3 copycat coupling; nothing on disk yet. |

---

## Stream: d10

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d10-B1 | complete | **84.80 ± 1.22** (3-seed) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d10-B2 | complete | (k=0.5 peak, 3-seed confirm) | complete |

### Batch 3
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d10-B3 | complete | (k=1.0 winner, 3-seed confirm) | complete |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d10-B4 | **complete (TERMINAL)** — mechanism-analyzed (turn_3 complete) | **3-SEED FULLY COMPLETE for all 3 depth arms**: rounds_8 mean 87.37; **rounds_16 (leader) mean ≈88.48**; rounds_24 mean 86.52 | complete | seed2/3 train + eval all COMPLETED | 0/0 | **TERMINAL**: correction-depth fails via a coverage gap. rounds_16 NOT a champion beat (mean ≈88.48, ~3.95pp below the 92.43 bar). |

### Batch 5
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d10-B5 | running (unchanged) | — | — | full job chain submitted: train×4 (64719742/44/46/48), eval×4 (64719743/45/47/49) — ALL still PENDING(Priority/Dependency), unchanged | 0/0 | Nothing started yet; nothing on disk. |

---

## Stream: d11

### Batch 1
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d11-B1 | complete | 65.48 ± 14.22 (3-seed, CI [47.28, 75.72]) | complete |

### Batch 2
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d11-B2 | complete | **87.96 ± 0.83** (3-seed, beta_0.5; CI [87.22, 88.89]) — superseded co-leader | complete |

### Batch 3
| Card | Status | Composite | Reanalysis |
|---|---|---|---|
| d11-B3 | complete | 87.09 ± 0.50 (3-seed, kappa_0.85) | complete |

### Batch 4
| Card | Status | Composite | Reanalysis | SLURM | ALGO/INFRA | Progress |
|---|---|---|---|---|---|---|
| d11-B4 | complete (TERMINAL) | **3-SEED CANONICAL**: cap_off (control) = 87.20 ± 0.44 ([86.67,87.56]); **gate_0.4 (BEST) = 87.70 ± 0.11 ([87.61,87.83])**; per-seed 87.61/87.83/87.67. Confirms seed-1 FALSIFIED/flat-null verdict — no lift vs B2 anchor (87.96). | complete (mechanism-analyzed, FINAL) | main eval array + seed2/3 eval + firing-probe relaunch (debug attempt 2) all COMPLETED, all 3 seeds (72/72 metrics total). Zero d11-B4 jobs remain in `squeue`. | 0/2 (INFRA — both under cap, both resolved) | **TERMINAL.** |

### Batch 5
| Card | Status | Composite | Reanalysis | SLURM | Progress |
|---|---|---|---|---|---|
| d11-B5 | running (unchanged) | — | — | full chain submitted: calibrate (64727896), 7-arm grid eval (64727897, Dependency), mechanism (64727898, Dependency) — ALL still PENDING(Priority/Dependency), unchanged | Full-velocity CBF-QP reroute on the FROZEN d07-B1 armA champion, training-free conformal-calibrated inverse-TTC trigger; nothing on disk yet. |

---

## Summary

- Total experiment cards: 49 across 11 streams (unchanged this tick)
- Completed/TERMINAL: 38 cards. Explicitly TERMINAL (mechanism-analyzed, stream advances to next batch): **d07-B3, d08-B2, d10-B4, d09-B5, d11-B4, pil_trajectory-B4, pil_control-B3** — 7 of 11 streams terminal at their latest batch (unchanged this tick). **offline_rl-B3 is the 8th-in-progress** (3-seed FALSIFIED confirmed, mechanism-analysis running).
- Running (active or SLURM-queued): 10 cards `running`, 1 card `analyzing` (offline_rl-B3, newly transitioned this tick)
- Skipped (reopen candidates): 0
- Active streams: 11/11 (none abandoned — no stream shows ≥3 consecutive skipped batches)
- **CROSS-STREAM CHAMPION (3-seed confirmed): d07-B3 tau_1.5 = 92.43 ± 0.69 (CI [91.89, 93.28])** — TERMINAL, unchanged this tick.
- **offline_rl-B3 reached 24/24 seed_3 density metrics this tick** — full 72/72 3-seed grid landed. 3-SEED FALSIFIED CONFIRMED: best β=6.0 = 63.33 [60.28,68.72], Δ+0.35pp vs anchor (flat-at-anchor). Card `running`→`analyzing`/turn_2; mechanism-analyzer in progress.
- d07-B4 seed_2 grid progressing: 3/12→5/12 tasks COMPLETED (2 new tasks started). Single-seed challengers exceeding the champion: τ=1.0/dmax_0.60=95.17, τ=1.0/dmax_0.30=94.89 (still awaiting 3-seed confirmation).
- d06-B3 seed3 eval 4/6→5/6 densities, one from complete.
- privileged_rl-B3: both trainings COMPLETE; both evals (seed2/seed3) still queue-blocked (Priority), unchanged.
- d10-B4 rounds_16 RULED OUT as champion beat (3-seed mean ≈88.48, ~3.95pp below the bar). Stream TERMINAL. d08-B2 also TERMINAL.
- **This tick's queue delta**: offline_rl-B3 seed3 eval reached 24/24 (last task 64700344_1 COMPLETED, 09:11:15 elapsed) → card `running`→`analyzing`/turn_2, 3-seed FALSIFIED analysis populated, mechanism-analyzer now running; d07-B4 seed_2 grid 3/12→5/12 tasks complete; d06-B3 seed3 eval 4/6→5/6. pure_rl-B3, privileged_rl-B3, pil_control-B4, d08-B3, d09-B6, d10-B5, d11-B5, pil_trajectory-B5 all remain unchanged/Priority-queue-blocked.
- No new SLURM failures this tick (full scan since last tick's cutoff 08:35 PDT / 15:35 UTC — 0 results beyond COMPLETED/RUNNING/PENDING); no `DependencyNeverSatisfied`; no stuck/abandoned streams.
- Subagent transcripts archived this tick: 3 new file-pairs (6 files) — `agent-a0b785c7779cbab6b` (experiment-mechanism-analyzer, "offline_rl-B3 mechanism-analyzer") → `offline_rl/B3/`; `agent-a28552c0657ec5895` (experiment-initial-analyzer, "offline_rl-B3 3-seed re-analyzer") → `offline_rl/B3/`; `agent-a6fc80eae6fda04e1` (maintainer, prior tick's own transcript) → `_maintainer/`. 0 updated, 0 unmatched. Timing ledger: 582 entries (3 new, 26 updated this tick).
