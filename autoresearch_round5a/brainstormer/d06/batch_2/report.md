# Brainstormer Report — Stream `d06`, Batch 2

**Stream**: d06 (cross-paradigm hybrid / improvement)
**Batch**: 2
**Total iterations**: 2 (iteration 1 = design + truncated; iteration 2 = field completion, same session)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)
**kkanbu profile**: scientist | **session_id**: b9847247-ec87-4da1-9304-925320e771ba | **learn**: false (all calls)

## Slot
- **Category**: scheme / training-objective transfer (closing-speed inverse-TTC penalty onto a fixed-order head). [verbatim, iteration_1]
- **Motivation**: "d06-B1's tail was diagnosed as cardinality-disambiguation (steering collapse), but the corrected closed-loop eval refuted the velocity caveat — so I genuinely don't yet know if the tail is bearing-loss or reactive-commitment. The scheme penalty is the control that separates these. If it closes the tail, the expensive architecture branch becomes unnecessary; if it fails, the result fails cleanly INTO the architecture fallback. Either outcome is informative within my own framework, which is my real falsifier." [verbatim, iteration_1]
- **Concrete config**: Move the fixed_vector (fixed-order MLP) head onto the **pure_rl PPO restore recipe** (restore-continuation from the pure_rl B0 checkpoint — gives the online reward channel d06-B1's BC student lacked), feeding the immutable (512,256,128) core. Add ONE new shaping term: a soft **inverse-TTC closing-speed penalty**, penalty proportional to `closing_speed * 1[range < d_gate]` (or `closing_speed / range` near contact), **gated on the shortest LiDAR beam**. The single swept scalar is that penalty's coefficient — no literature constant; pilot over a small range, do not pin blindly. Everything else held at the B0/B1 recipe; **do NOT re-tune entropy**. Differs from d06-B1: RL recipe (not BC), one new shaping coefficient, SAME fixed-order head (no architecture change). Note (kkanbu): the penalty is action-dependent, so it is NOT Ng-1999 policy-invariant by default — the verdict rests entirely on the per-density falsifier, not borrowed invariance. [verbatim, iteration_1]
- **Expected outcome**: The δ0.16 OOD-tail success should lift by **roughly +3 to +5 pp** over fixed_vector's 70.42 tail band, pushing the composite a few points above the 79.20 within-stream baseline and toward the pure_rl 83.00 anchor — because braking-at-conflict (the inverse-TTC penalty firing only when range/closing-speed collapses) directly attacks the positive-vx charge-through-clutter failure measured at point-blank, while the gating leaves the open-field mid-density bands untouched (δ0.01/δ0.02 stay flat). Deliberately NOT a broad composite jump: a targeted per-density tail lift, not a window-slide. "If everything below d0.12 just moves around, that's the mirror-image over-braking trap, not a genuine fix." [verbatim, iteration_2]
- **Expected falsification**: "The hypothesis H about stream d06 is FALSIFIED if metric M = δ0.16 success does not move by Δ ≥ +3 pp over fixed_vector 79.20 WHILE the mid-density bands δ0.01 and δ0.02 hold flat (no regression beyond noise) — i.e. either the tail fails to close, or it only closes by giving back δ0.01/δ0.02, in which case I am seeing bearing-loss / global over-braking rather than the reactive-commitment fix the inverse-TTC term was meant to be." [verbatim, iteration_2]
- **Immutables self-check**: pass — all 8 program.md §5 immutables respected (positive evidence):
  1. LIDAR only: penalty gated on the shortest LiDAR beam; obs = fixed-order LIDAR + goal (pure_rl is LIDAR); no depth/camera/RGB — OK.
  2. Locomotion frozen: a navigation-policy reward-shaping change on the pure_rl restore; hierarchical loco checkpoint untouched, no gradients into it — OK.
  3. Env fundamentals fixed: only a new reward shaping coefficient added; physics / 30×30 room / obstacle-gen logic unchanged — OK.
  4. Eval pipeline fixed: full six-density sweep with the fixed composite weighting; the δ0.16 emphasis is a falsifier reading, not a pipeline change — OK.
  5. Training-data scale fixed: online PPO restore (~RL steps), no demo dataset, no 10× scale-up — OK.
  6. Core MLP (512,256,128) immutable: "fixed-order MLP feeding the immutable (512,256,128) core"; the head is auxiliary, core weights untouched — OK.
  7. Env = Go1NavigationForestEnvV5: pure_rl restore runs on V5 — OK.
  8. No curriculum: density fixed at δ=0.04; the inverse-TTC coefficient is a FIXED scalar within each run (swept ACROSS separate pilot runs, NOT annealed across training steps); §5 explicitly permits RL reward-structure / shaping changes — no per-step schedule of density or reward weights — OK.
  (No VIOLATION flagged → no neutral clarifying iteration was required.)
- **Anchor reference**: **[pure_rl]** — verbatim from iteration_2. Lineage: the experiment is the pure_rl PPO restore recipe (restore-continuation from the pure_rl B0 checkpoint) with one added shaping term. Threshold = max-of-referenced = pure_rl 83.00. Valid per ADR 0009: pure_rl is non-provisional and non-abandoned.
- **Source iteration**: [iteration_1.md](iteration_1.md) (design + motivation + concrete config); [iteration_2.md](iteration_2.md) (expected outcome, expected_falsification, anchor_reference).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d06-B1 is complete/corrected, reopen_candidate=false) | n/a | n/a | n/a |

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | scheme / training-objective transfer | Move the fixed-order head onto the pure_rl PPO restore recipe and add ONE swept inverse-TTC closing-speed penalty (gated on the shortest LiDAR beam) on the immutable (512,256,128) core, to test whether d06-B1's δ0.16 tail is reactive-commitment (closes with braking-at-conflict) rather than bearing-loss | filled |

## Relay note (no-decide, per §6)
The team-lead dispatch framed B2 toward the ARCHITECTURE branch (a bearing-preserving encoder); the websearcher's kkanbu and d06-B1 part-7 both pointed at the SCHEME branch. Both framings were surfaced to kkanbu verbatim and neutrally in iteration_1. Kkanbu authored the slot and committed explicitly to the **SCHEME branch** ("not reluctantly"), parking the bearing-preserving head as the documented fallback the scheme-only result "fails into." The brainstormer recorded this choice as-is and did not override it. kkanbu self-flagged moderate confidence (graph 0.62 / llm 0.55) that the exact Δ magnitudes and anchor pick are reconstructed from his reasoning patterns + sibling pure_rl/d10 proposals rather than recovered verbatim; the response was not `flagged`.
