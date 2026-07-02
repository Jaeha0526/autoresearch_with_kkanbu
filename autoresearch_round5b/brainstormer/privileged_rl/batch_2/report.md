# Brainstormer Report — Stream `privileged_rl`, Batch 2

**Stream**: privileged_rl
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: reward-shaping — potential-based `goal_progress` strengthening on the B1 enriched/asymmetric-critic recipe (single-coefficient mutation).
- **Motivation**: `privileged_rl-B1` (3-seed 86.56 ± 2.42, CI [84.33, 89.17]) is a COLLISION→TIMEOUT caution dial. Its δ=0.16 collision-aversion (35→18 collisions, +11.3pp → round's best 0.16 = 75.3%) is ROBUST across all 3 seeds = the intended enriched-critic effect and MUST be kept. Its only deficit vs the champion (85.83) is a SEED-VARIABLE mid-band (δ=0.02-0.12) TIMEOUT tax (−2.3..−5.3pp), worth ~2.9-3.65 composite points (CF: full recovery → 89.48; half → 88.02; seed_2 already realizes 89.17). B1's diagnosis is that "the shaped reward barely penalizes timeout," so the policy lands seed-variably on a near-flat-in-hesitancy plateau. Strengthening the already-potential-based `goal_progress` densifies the per-step progress gradient (raises the opportunity cost of lingering) to pull the mid-band toward commitment, while the Ng-Harada-Russell 1999 invariance theorem provably protects the robust δ=0.16 collision-averse optimum.
- **Concrete config**: Fork the exact `privileged_rl-B1` build (`worktrees/privileged_rl/B1-E1`: +16D critic-only ground-truth clearance descriptor on `privileged_state`, actor LIDAR-only 75D, restore=None from-scratch, B0 rl_config verbatim — {entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_envs=256, num_timesteps=5e8}, action_history_len=3). Make EXACTLY ONE change, in `configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py` `reward_config.scales`: **`goal_progress: 50 → 100`** — a 2× scaling of the verified potential-difference shaping term `goal_progress = (prev_dist − curr_dist)/reference_distance` (potential Φ = −goal_distance/reference_distance; source `go1_navigation_env_v3.py:430`); held CONSTANT across all training steps (not a schedule). Everything else (all other reward weights, rl_config, network, env, δ=0.04, eval config) byte-identical to B1. 1+2 seed protocol (seed 1, then gate to seeds 2,3 unless seed-1 composite < 10%). Eval = final-checkpoint six-density sweep with determinism flags, identical to B1. Re-verify the δ=0.16 collision-aversion survives via the collision-vs-timeout failure-mode decomposition the mechanism-analyzer ran for B1. (NOT folded in, to keep attribution clean: best-checkpoint/seed selection, entropy_cost cut, warm-start, clearance-gated timeout penalty — the last is the explicit batch-3 fallback.)
- **Expected outcome**: 3-seed composite mean recovers a substantial fraction of B1's mid-band timeout tax toward the CF ceiling — target **≥ 88** (between half-recovery 88.02 and full 89.48; seed_2's 89.17 is the existence proof), with the **CI lower bound ≥ ~86 → clears the champion 85.83 and TAKES the title**, and a tightened seed spread (densified progress gradient pulls seed_3's dithering toward seed_2's commit regime). δ=0.16 success **retained at ~73-77%** (collision-aversion protected by NHR invariance; NOT regressing toward B0's 64%). The composite move is attributable to the single `goal_progress` 50→100 change.
- **Expected falsification**: Hypothesis H (a 2× potential-based `goal_progress` strengthening recovers B1's mid-band timeout and converts the favorable-but-inconclusive rotation into a CI-robust champion) is FALSIFIED if the 3-seed composite mean does NOT clear the +2pp bar (≥ 87.83) AND the CI lower bound does NOT clear the champion (85.83) — OR if the δ=0.16 collision-aversion regresses (δ=0.16 success < ~73%, drifting back toward B0's 64% via re-opened collisions). H requires the mid-band to recover WITHOUT re-opening the densest cell.
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in iteration_1.md §4.5). Key checks: (1) actor stays LIDAR-only 75D, the +16D enrichment is critic-only privileged STATE (defining feature of this stream, not actor perception); (3) `goal_progress` is a §5-permitted reward coefficient, not an environment fundamental; (8 — the curriculum-leak guard) `goal_progress=100` is a CONSTANT coefficient FIXED across all training steps (B1's 50 → a fixed 100, NOT a within-run ramp), δ=0.04 throughout — explicitly not curriculum.
- **Anchor reference**: `null` (paradigm stream, ADR 0009; bar = own-stream anchor 85.83 / +2pp = 87.83, carried by the falsification clause).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | — | — | — |

No `privileged_rl` card in any prior batch carries `reopen_candidate: true`.

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | reward-shaping (potential-based) | Keep B1's enriched/asymmetric critic; 2× the potential-based `goal_progress` (50→100) to recover the mid-band timeout WITHOUT re-opening the NHR-invariance-protected δ=0.16 collision-aversion — the +2pp / CI-robust champion path | filled |
