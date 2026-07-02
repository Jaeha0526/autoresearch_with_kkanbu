# Seed-1 analyzed streams (DO NOT flag as "analyzer overdue")

> The experiment-initial-analyzer INTENTIONALLY leaves card `status` at
> `reviewed_pass`/`reviewed_suggest`/`running` for the seed-1 stage (it is NOT the
> final invocation — that comes after seeds 2+3). The true "analyzed" signal is
> **card part 5 (`5_actual_result`) populated** — check THAT, not `status`.
> Maintainer: cross-reference this file; do not report these as overdue/trigger.

| Stream | Seed-1 verdict (provisional, unweighted vs anchor) | Seeds 2+3 jobs |
|---|---|---|
| offline_rl | REFUTED — expectile 0.7→0.85 composite 68.67 vs 72.39 (tail dropped, dial wrong way); not cratered | trains 64545739/41 (DONE), evals 64545740/42 |
| privileged_rl | FALSIFIED — k=3→1 composite 87.50 vs 90.33; δ=0.16 67% vs 64% (rose, didn't drop → k not the OOD filter); not cratered; from-scratch-vs-restore confound | trains 64548889/91, evals 64548890/92 |
| d07 | **SUPPORTED** — privileged-critic VALUE-transfer→IQL, λ=0.3 best composite 78.33 (+5.94); OOD tail lifts (δ12 43.7→60) δ01 holds; not cratered | λ=0.3 only: trains 64549445/47 DONE. Evals FAILED (no best/, val_loss_smooth EMA pathology) → FIXED db_d07_b1_seeds commit 5f57962a75, RE-EVAL 64559226(s2)/64559227(s3). 3-seed reconcile caveat: seed1 smoothed-argmin vs seeds2/3 raw-argmin; seed3 instability may widen spread. |
| d09 | FALSIFIED — masked-beam aux; no λ clears +5pt differential (λ=0.3 −3.7); gain concentrates in-distribution, collapses OOD; not cratered | λ=0.3+λ=0: trains 64554545/47/49/51, evals 64554546/48/50/52 |
| d06 | FALSIFIED — critic value-distillation; both arms far below 87.50 bar (all_states 68.00, in_dist 76.67); broad distill (all_states) destabilizes (16% falls @δ=0.01) < in_dist; not cratered | both arms ×2: trains 64556979/90/64557002/04, evals 64556989/91/64557003/05 |
| pil_trajectory | **SEED-1 VERDICT INVALIDATED** (re-eval in progress). Diagnosis di_pil_traj_baseline = **eval-pipeline BUG (wrong lookahead_index)**: 02_eval.sh used lookahead 1/1/0 (read from TRAINING config=1) but anchor + all canonical V5 eval configs use **5**. Hits ALL 3 ARMS → the FALSIFIED mode-averaging verdict is NOT trustworthy (proof: prep trajectory_h1 V5-k1 net = 81% @0.04 at lookahead=5 vs B1 baseline 46% at lookahead=1). Trained ckpts VALID — eval-only fix. | **FIXED (commit 9ab12b14a9, ALGO attempt #3, 2/5 remaining)** — re-eval jobs 64558256(baseline L5)/64558257(control L4)/64558258(wta L5), EVAL-ONLY no retrain. seeds 2+3 STILL HELD until corrected seed-1 re-eval lands. After re-eval → re-analyze (mode-averaging question re-opens; controller looking 5 ahead may behave differently). RESIDUAL: if baseline still <71.83 at L5 → v2-converter/k1 dataset confound (design Q, not debug). |

| pil_control | **BATCH-1 COMPLETE — FALSIFIED (seed-1, INFORMATIVE), card status=complete**. Full-obs Jacobian penalty λ∈{0,1.5,2.0,2.5}: λ≥1.5 ALL cratered (~0%, training collapse). MECHANISM (jacrev): penalty prior "sensitivity=nuisance" is STRUCTURALLY INVERTED — healthy policy puts 84.5% Jacobian mass on 2 goal-steering dims, 0.04% on 64 LIDAR dims → uniform penalty crushes GOAL-steering first (not LIDAR). full-obs λ*=0.005 vs LIDAR-only λ*=14.6 (~2800×). Tools promoted: jacobian_sensitivity_by_region.py, jacobian_penalty_collapse_surrogate.py. | **ADVANCED TO BATCH 2** — ws_pil_control_b2 (websearch) dispatched. Batch-2 design: LIDAR-only Jacobian at LARGE λ {5,15,30} (mass bites past λ*≈14.6), score on LIDAR-sensitivity-mass rise + OOD-tail lift NOT val loss. "Smaller λ" REFUTED (even 0.05 is 10× past cliff). |

| d10 | leaning FALSIFIED (provisional seed-1) — restore-cont, clip_epsilon sweep {0.10,0.15,0.30}: control 0.15=87.00 (reproduces anchor 87.5 ✓), 0.10=86.17, 0.30=84.67; best=CONTROL, both mutated arms WORSE, directional hypothesis REFUTED (looser=worse, monotone); not cratered; restore validated all 3 arms | **seeds 2+3 SUBMITTED** (6 chains, trains 64560391/93/95/97/99/401, evals 64560392/94/96/98/400/402). 3-seed re-analyze → confirm ordering robust vs seed noise. |
| pure_rl | SUPPORTED-ish (provisional seed-1) — restore-cont, mutated axis (entropy): composite 89.83 (+2.33 vs anchor B0 87.50); OOD tail δ0.12 +14 (83 vs 69), low/mid at ceiling; NOT FALSIFIED (SUPPORTED@0.12, 0.16 −2 noise); not cratered; FIRST restore_compat.py end-to-end validation | **seeds 2+3 SUBMITTED** (trains 64560172/74, evals 64560173/75). 3-seed re-analyze on completion. |
| d11 | SUPPORTED-ish (provisional seed-1) — restore-cont, discounting 0.9908→0.997: composite 88.83 (+1.33 vs anchor pure_rl-B0 87.50); directional hypothesis CONFIRMED (δ0.12 +9pp 69→78, anchor non-monotone dip → monotone tail); falsif SPLIT (operational M≥89.50 missed by 0.67 single-seed, scientific falsifier SUPPORTED); not cratered; restore shim validated | **seeds 2+3 SUBMITTED** (trains 64560138/40, evals 64560139/41). 3-seed re-analyze on completion → arbiter of whether M crosses 89.50 + δ0.12 lift holds. |

**offline_rl is now 3-SEED FINAL (FORMALLY FALSIFIED, composite 70.14±1.42 vs 72.39) and in MECHANISM-ANALYZE (ma_offline_rl) → on completion = batch-1 COMPLETE → advances to batch 2. offline_rl ALSO now SUBMITTED batch-2 seed-1 (AWR temp sweep, jobs 64558328-33).**
Running pattern (seed-1 / provisional except offline_rl final): 4 FALSIFIED (offline_rl, privileged_rl, d09, d06) + 1 SUPPORTED (d07: privileged-critic value-transfer→IQL, λ=0.3, +5.94, OOD tail lifts).

Next step per stream: seeds 2+3 complete → experiment-initial-analyzer re-runs (mean±CI, §2)
→ experiment-mechanism-analyzer (parts 6-7, with the flagged confounds).
Updated 2026-06-25 ~00:5x by the orchestrator.
