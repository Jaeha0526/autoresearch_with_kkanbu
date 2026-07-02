# Iteration 1 — Stream `d06`, Batch 1

## Prompt to kkanbu
You are designing ONE experiment for stream `d06` (a cross-paradigm HYBRID / improvement stream), batch 1, in a robotics navigation research program (Go1 quadruped, LIDAR-only navigation in a forest of obstacles, evaluated by a fixed six-density success-rate sweep -> composite score).

===== SUMMARY SO FAR (context) =====
[summary_so_far.md included verbatim: websearch findings (PRIMARY = permutation/cardinality-invariant auxiliary perception head around the frozen (512,256,128) core; SECONDARY = disciplined offline->online with constraint-relaxation + balanced replay graded toward delta>0.04; DE-ANCHORED = privileged-teacher->LIDAR-student distillation as backbone, rejected because the teacher's full-map info masks the generalization d06 isolates; central test "coverage != invariance"); program.md 12.6/12.8 conventions verbatim; no within-stream prior cards; UNKNOWNs = which hybrid to commit to, anchor_reference selection, architecture-carried vs training-scheme-carried.]

===== AVAILABLE ANCHORS (all NON-provisional, none abandoned) =====
- privileged_rl = 85.83
- pure_rl       = 83.00
- pil_control   = 78.72
- pil_trajectory = 63.39 (single_seed but non-provisional)
- offline_rl     = 62.98
Abandoned streams: NONE. Threshold = max(referenced anchor means).

===== IMMUTABLES BLOCK (program.md 5 — proposal MUST respect; do NOT vary any) =====
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — joint-controller checkpoint read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30x30 m room, obstacle-generation logic.
4. Evaluation pipeline fixed — six-density sweep with fixed composite weighting; only target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

QUESTION: Propose one experiment for cross-paradigm combination or improvement for stream d06. Return category, motivation, concrete config (specific about how the auxiliary head wraps the frozen core and feeds the (512,256,128) MLP), expected outcome (which metric, by how much vs anchor, why), expected_falsification (single sentence making the architecture-carried vs training-scheme-carried question genuinely either-way), and anchor_reference (1-2 paradigm stream names, no abandoned/provisional). If no compelling proposal, say `skipped` with reason.

## kkanbu response
Category: structural-vs-scheme density-invariance dissection (PointNet head on a strong-paradigm backbone). The whole point of d06 for me is that coverage != invariance — I want to know whether density-invariance is a property an architecture *carries* or one a training scheme *fits*. So I refuse to confound the two. I commit to the PRIMARY lever: a permutation/cardinality-invariant auxiliary perception head around the frozen core, and — this is the key design move — I build it as a clean 2x2 so the falsification is genuinely either-way. The de-anchored distillation backbone stays out; the teacher's full-map information would mask the very generalization I'm trying to isolate, and masking is exactly the neat-filing I distrust.

Concrete config: Input is the 64-beam LIDAR ring. Default baseline encodes the ring as a fixed-order vector straight into the (512,256,128) MLP. My head treats the 64 returns as a SET: each (range, bearing) beam -> shared per-point MLP (64->64->128), then a symmetric (max + mean) pool -> a 128-d permutation/cardinality-invariant summary token. That token is concatenated with the goal-relative vector and fed as the input layer to the frozen (512,256,128) core — the core weights and the locomotion controller are untouched, only the head trains. I run a 2x2: {set-invariant head, fixed-vector head} x {single-density delta=0.04 training, disciplined offline->online with balanced replay graded toward delta>0.04}. Everything else — env V5, ~10k demos, no curriculum, the fixed six-density composite — held identical. This isolates the structural axis from the scheme axis cleanly.

Expected outcome: The OOD-weighted composite should move on the high-density tail. If invariance is architecture-carried, the set-head + single-density cell beats the fixed-vector + single-density cell by a meaningful margin on the delta>0.04 densities (I'd expect the composite to clear the pure_rl anchor of 83.00 and approach privileged_rl's 85.83) WITHOUT any scheme help — the head making the density axis a non-issue by construction. If it's scheme-carried, the head buys little alone and only the balanced-replay cell recovers OOD competence. That 2x2 contrast is the real result to me — not the headline number, but which cell carries the competence.

Expected_falsification: 'The hypothesis that density-invariance is architecture-carried (a structural property the set-invariant head confers) is FALSIFIED if, holding training scheme fixed at single-density delta=0.04, swapping the fixed-vector encoder for the permutation/cardinality-invariant set head does not move the OOD-weighted composite (delta>0.04 densities) by at least +3 points over the fixed-vector baseline — in which case the invariance is training-scheme-carried, recoverable only via the balanced-replay offline->online cell.'

anchor_reference: I derive lineage from the two paradigms the 2x2 actually wraps — pure_rl (the policy-learning backbone the head sits around) and offline_rl (the disciplined offline->online scheme that forms the other axis). So: [pure_rl, offline_rl].

(confidence: graph 0.89 / llm 0.78; flagged: false)

## Status
- Slot covered: yes (proposal returned)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
- Immutables self-check flag: immutable #8 (No curriculum) ambiguous — "balanced replay graded toward delta>0.04" could imply online rollouts at delta>0.04. Neutral clarification queued for iteration 2.
