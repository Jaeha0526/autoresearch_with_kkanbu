# Iteration 1 — Stream `pil_trajectory`, Batch 4

kkanbu session: fb73f4ad-a96a-4283-a4b1-af375f9d4bb6 (new; learn=False; profile=scientist)

## Prompt to kkanbu
You are designing ONE experiment slot for stream `pil_trajectory`, batch 4 (R5a) — the PIL trajectory (waypoint-action) paradigm. Below is the consolidated context, then the immutables you must respect, then the question.

=== CONTEXT (summary_so_far.md) ===
## This batch's websearch converged (you returned ENOUGH on turn 2 of the websearch):
- B3's nudge-head residual = the head UNDER-FIRES the corrective lateral offset δ because the corrective-δ supervision is ZERO-DOMINATED: open-space frames (δ≈0) are the majority and bias the head toward 0, so on the rare non-zero gated-conflict frames it emits ~0. Named literature match: Deep Imbalanced Regression (Yang et al., ICML 2021, arXiv 2102.09554) — toolkit LDS / FDS / Focal-R.
- The conflict subset is ALREADY gated (B3's danger-window gate), so a static OFFLINE per-sample loss reweight realizes "concentrate supervision on the hard tail" with no online expert loop (HG-DAgger arXiv 1810.02890 is the conceptual precedent only).
- Your committed B4 lever (websearch ENOUGH): reweight the EXISTING B3 nudge-head corrective-δ regression loss toward the rare non-zero gated-conflict frames using Focal-R (error-driven focal-loss-for-regression), PREFERRED over LDS static inverse-density — error-driven self-targets the under-fired residuals and backs off already-winnable frames (cheapest to attribute, avoids the blunt-global-penalty trap). Single swept scalar = the Focal-R focusing parameter γ (no literature constant — pilot a small grid). Myopia (multi-step/multi-waypoint, arXiv 2505.00237) is a DISTINCT second axis, kept OUT of B4 (it is the fallback if Focal-R saturates).

## program.md §12.5 (pil_trajectory conventions, verbatim):
- 10 waypoints [x1,y1,...,x10,y10], trajectory_scale = 5.0 m (output = tanh(·)*5.0), pinned at 5.0.
- Pure-pursuit: waypoints → 3D velocity; lookahead_index is which waypoint pursuit chases.
- Network: TrajectoryPolicyNetwork (75D → core MLP (512,256,128) → 20-dim waypoint output).
- Demo: data/imitation/forest/v5_clean_trajectory.hdf5 (horizon 10).
- Known issue: trajectory-mode underperforms velocity-mode at high density — design with this as context.

## pil_trajectory-B3 (the DIRECT parent, status complete):
B3 = auxiliary lateral-offset NUDGE head on the FROZEN B0 core (512,256,128), gated on a sensed danger-window conflict (forward ±45° cone, trips at <3.0m), emitting ONE bounded signed δ (δmax=1.0m) on the near-field waypoints pure-pursuit chases, lookahead=3 train+eval-consistent. Trained head-only on v5_clean_trajectory at fixed δ=0.04; δ supervised toward gate*clip(expert_lat − core_lat, ±δmax), zero offset in open space.
- RESULT: NUDGE 3-seed composite 78.48 ± 0.92 (per-seed 77.28/79.11/79.06); vs matched static_lo3 baseline (74.39) = +4.09 pp ATTRIBUTABLE head gain; nudge−baseline lift monotonic in density: +0.0/-0.3/+1.7/+2.7/+5.3/+8.3 pp. Load-bearing falsifier (sensed-but-committed collisions, gate-reconstruction harness collision_split.py): DROPPED at both dense bands all 3 seeds (d0.12 38→29.7 = -22%; d0.16 50→44.3 = -11%); 0 coverage-blind collisions → ring always saw obstacle. NOT falsified.
- MECHANISM (why +4.09 saturates): HEAD UNDER-FIRES. On 75-90% of dense committed conflicts the gate correctly opens but the head emits ~0 δ (clearance delta ≈ 0.000m vs the flip-set's +0.24m). Offline gate reconstruction: gate fired on 100% of same-obstacle residuals → bottleneck is the HEAD, not the gate = head-saturation, most plausibly because the corrective-δ supervision is zero-dominated. Room EXISTED (67% of residuals had >1.2m passable corridor). Secondary single-δ MYOPIA (10%→25% residuals hit a NEIGHBOR obstacle).
- Part-7 direction (your own prior words): "attack the head's zero-bias, hold everything else frozen ... change ONE axis — the corrective-δ supervision on the gated-conflict subset (reweight/rebalance so the conflict cases aren't drowned by the zero-dominated open-space majority). H is falsified unless the residual clearance delta on gated-but-zero conflicts rises above ~0 AND d0.16 success lifts further WITHOUT giving back the d0.12 gain or regressing the low-density bands."
- CROSS-STREAM verdict: this residual is a FIXABLE head output-coverage limit (room existed, gate fired) — NOT the d06-B2/d10-B3/d11-B3 frozen-loco closing-speed brake wall. Focal-R is the right tool only because the limit is supervision coverage, not physics.

## Stream anchor: pil_trajectory composite 63.39 (non-provisional). Improvement is measured over the B3 NUDGE baseline (3-seed 78.48 / +4.09 over matched static_lo3), not merely over the weak 63.39 anchor.

=== IMMUTABLES (program.md §5 — your proposal MUST respect these; do not vary any) ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

=== QUESTION ===
Propose ONE experiment in PIL-Trajectory for pil_trajectory-B4. The single axis is the Focal-R focusing parameter γ — a supervision-REWEIGHT of the EXISTING B3 corrective-δ regression loss on the gated-conflict subset; the gate, the bounded single δ (δmax=1.0m), lookahead=3, the matched B0 recipe (frozen core + head-only, lr 1e-3 constant, batch 1024, patience 20, horizon 10, scale 5.0, v5_clean_trajectory), and the frozen core MLP are ALL held fixed. This is a supervision-reweight, NOT a new head/architecture/gate change.

Return: category; motivation; concrete config (EXACT Focal-R reweight form — per-sample weight as a function of corrective-δ error and γ; how it applies ONLY to the gated-conflict subset; the δ≈0 open-space majority handling; the small γ PILOT GRID; everything frozen); expected outcome (which metric moves, by how much vs B3 nudge baseline 78.48/+4.09, esp. d0.16); expected_falsification (TWO-SIDED clause reusing collision_split.py); anchor_reference (paradigm stream → null, confirm). ALSO re-affirm Focal-R (error-driven) over LDS (static inverse-density) with the exact regression form. If you need more context, say what. If no compelling proposal, say so and propose `skipped`.

## kkanbu response (verbatim; turn 1; truncated by token cap mid-"expected_falsification")
category: supervision-reweight (Focal-R on the gated-conflict corrective-δ loss).

motivation: The B3 mechanism is clean — the gate fires on 100% of same-obstacle residuals, room existed (67% had >1.2m passable corridor), yet the head emits ~0 δ on 75-90% of dense committed conflicts. That's not a physics wall, it's a supervision-coverage limit: the corrective-δ target is zero-dominated by the open-space majority, so the head learns the safe mean. This is exactly the kind of single-axis lever I like — hold everything frozen, change ONE thing (the per-sample weighting of the conflict loss), and the falsifier reads directly off the clearance delta. Cheapest reliable route to the missing competence.

concrete config: Keep the existing B3 head-only L2 (or smooth-L1) regression loss on δ, target = gate*clip(expert_lat − core_lat, ±δmax=1.0m). Define per-sample error e_i = |δ_pred,i − δ_target,i| (the head's prediction error vs its supervised target). Focal-R weight: w_i = (σ(|β·e_i| + ζ))^γ in the paper's form, or the simpler w_i ∝ |e_i|^γ — I'll use w_i = |e_i|^γ normalized so mean(w_i) = 1 over the batch to keep the effective LR matched to B3. CRITICAL: the reweight applies ONLY to the gated-conflict subset (gate open). The δ≈0 open-space majority keeps its UNCHANGED B3 loss — w=1, untouched — so we don't disturb the mass the head already gets right. γ=0 reduces exactly to B3 (control). γ-PILOT GRID: {0, 0.5, 1.0, 2.0} swept as the single scalar. FROZEN: core MLP (512,256,128), gate (±45° cone, <3.0m), δmax=1.0m, lookahead=3 train+eval-consistent, lr 1e-3 constant, batch 1024, patience 20, horizon 10, scale 5.0, v5_clean_trajectory, δ=0.04 train density. Stage 1+2 seeds.

expected outcome: The mechanism is targeted, so I expect movement concentrated where B3 under-fired — the dense tier, especially d0.16. The clearance delta on gated-but-zero conflicts should rise off ~0.000m toward the flip-set's +0.24m; d0.16 success should lift beyond B3's +4.09-over-baseline (B3's dense lift was already monotonic +5.3/+8.3pp, so the headroom is real). Low-density bands (d0.01-0.08) should be FLAT — the gate rarely opens there, so the reweight barely touches them. If γ is too large I expect the mirror-image trap: over-firing δ on marginal conflicts that trades back the d0.12 gain — that's exactly what the two-sided falsifier guards.

expected[TRUNCATED BY TOKEN CAP — continued in iteration_2]

(graph confidence 0.633; llm_confidence 0.7; flagged=false)

## Status
- Slot covered: partial (config + motivation + expected outcome complete; expected_falsification + anchor_reference + Focal-R-vs-LDS reaffirmation truncated → continued turn 2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist in this stream)
- Extra context kkanbu requested: none (token-truncated mid-answer, not a context request)
