# Brainstormer Report — Stream `d06`, Batch 1

**Stream**: d06 (cross-paradigm HYBRID / improvement)
**Batch**: 1
**Total iterations**: 2
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no prior d06 batch)
**kkanbu profile**: scientist | **session_id**: 5c4d2d75-d0cb-4410-ae16-0625b05c8429 | **learn**: false (all calls)

## Slot
- **Category**: structural-vs-scheme density-invariance dissection (permutation/cardinality-invariant PointNet-style head on a strong-paradigm backbone).
- **Motivation**: "coverage != invariance — I want to know whether density-invariance is a property an architecture *carries* or one a training scheme *fits*. So I refuse to confound the two." The de-anchored privileged-teacher distillation is rejected because "the teacher's full-map information would mask the very generalization I'm trying to isolate."
- **Concrete config**: Input = 64-beam LIDAR ring. Default baseline encodes the ring as a fixed-order vector straight into the (512,256,128) MLP. The proposed head treats the 64 returns as a SET: each (range, bearing) beam -> shared per-point MLP (64->64->128), then a symmetric (max + mean) pool -> a 128-d permutation/cardinality-invariant summary token. That token is concatenated with the goal-relative vector and fed as the input layer to the frozen (512,256,128) core; the core weights and the locomotion controller are untouched, only the head trains. Run as a **2x2**: {set-invariant head, fixed-vector head} x {single-density delta=0.04 training, disciplined offline->online with balanced replay}. Everything else held identical: env V5, ~10k demos, no curriculum, fixed six-density composite. **offline->online cell (corrected in iteration 2)**: all online rollouts collected at the fixed delta=0.04; "balanced replay graded toward delta>0.04" is replay re-weighting over data collected entirely at delta=0.04 (up-weight/re-sample the within-density high-clutter LIDAR tail) — no environment ever run above delta=0.04.
- **Expected outcome**: OOD-weighted composite should move on the high-density (delta>0.04) tail. If invariance is architecture-carried, the set-head + single-density cell beats the fixed-vector + single-density cell by a meaningful margin on delta>0.04 WITHOUT scheme help, with the composite expected to clear the pure_rl anchor (83.00) and approach privileged_rl (85.83). If scheme-carried, the head buys little alone and only the balanced-replay cell recovers OOD competence. The 2x2 contrast (which cell carries the competence) is the result, not the headline number.
- **Expected falsification**: "The hypothesis that density-invariance is architecture-carried (a structural property the set-invariant head confers) is FALSIFIED if, holding training scheme fixed at single-density delta=0.04, swapping the fixed-vector encoder for the permutation/cardinality-invariant set head does not move the OOD-weighted composite (delta>0.04 densities) by at least +3 points over the fixed-vector baseline — in which case the invariance is training-scheme-carried, recoverable only via the balanced-replay offline->online cell."
- **Immutables self-check**: pass — all 8 program.md 5 immutables respected.
  1. LIDAR only: head consumes only the 64-beam LIDAR ring + goal-relative vector; no depth/camera/RGB — OK.
  2. Locomotion frozen: "the core weights and the locomotion controller are untouched" — OK.
  3. Env fundamentals fixed: env V5 obstacle-generation/physics/room unchanged; only the LIDAR encoder + training scheme vary — OK.
  4. Eval pipeline fixed: "the fixed six-density composite held identical"; only target density varies — OK.
  5. Training-data scale fixed: "~10k demos held identical" — no scale-up — OK.
  6. Core MLP (512,256,128) immutable: set head is an auxiliary perception module AROUND the core; "the core weights ... untouched, only the head trains" — auxiliary heads around the core are free (12.8) — OK.
  7. Env = Go1NavigationForestEnvV5: stated explicitly ("env V5") — OK.
  8. No curriculum: single-density cell trains at fixed delta=0.04 with no density schedule; offline->online cell was FLAGGED at iteration 1 (ambiguous "graded toward delta>0.04") and RESOLVED at iteration 2 — kkanbu confirmed all online rollouts collected at the fixed delta=0.04 and "graded toward delta>0.04" is replay re-weighting over fixed-density data only, no environment ever run above delta=0.04 — OK.
- **Anchor reference**: [pure_rl, offline_rl] — both non-provisional, non-abandoned. Lineage: pure_rl is the policy-learning backbone the head wraps; offline_rl is the disciplined offline->online scheme forming the second 2x2 axis. Threshold = max(83.00, 62.98) = **83.00**.
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal); [iteration_2.md](iteration_2.md) (immutable #8 resolution).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d06 has no prior batch) | n/a | n/a | n/a |

## Skipped slot (if applicable)
N/A — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | structural-vs-scheme density-invariance dissection | 2x2 {set-invariant LIDAR head vs fixed-vector} x {single-density delta=0.04 vs offline->online replay re-weighting} around the frozen (512,256,128) core, to test whether density-invariance is architecture-carried or training-scheme-carried | filled |
