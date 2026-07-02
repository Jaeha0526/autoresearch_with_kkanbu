# Brainstormer Report — Stream `d09`, Batch 4

**Stream**: d09 (totally-new-idea / paradigm-discovery; anchorless per §12.6)
**Batch**: 4
**Total iterations**: 2 (1 design turn + 1 completion turn; truncation, not a redesign)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none — B1/B2/B3 all `reopen_candidate: false`)

## Slot
- **Category**: derived-coverage BC anchoring of the >3m-clearance / near-empty regime — DART-route, single-axis vs the d09 OFF baseline.

- **Motivation** (kkanbu, verbatim): "B1 told me any shared-trunk aux STEALS the avoidance control gain; B2 told me a frozen-core downstream patch can't manufacture a flip event the policy never makes — the failure is upstream; B3 told me, in my own part-7 verdict, that the disease is COVERAGE, not the penalty — the BC policy free-runs precisely where the demos never anchored it (>3m clearance, near-empty). So B4 stops touching the objective entirely and attacks the one thing my own evidence keeps pointing at: the demos don't anchor control behavior in the sparse/open regime, so the high-gain committed circuit free-runs there. But I refuse to collapse coverage and generalization — that's Chollet's worry and it's load-bearing here. So this experiment is built to distinguish a genuinely density-invariant control circuit from a memorized union of synthesized states."

- **Concrete config** (kkanbu, verbatim):
  - **ROUTE = DART optimized-noise (not DADAgger).** "I pick DART because it manufactures off-manifold RECOVERY states purely offline from the v5_clean supervisor without ever rolling the student out — DADAgger needs the student's action-variance to flag states, which risks leaning on the very free-running policy I'm trying to fix."
  - **Construction:** "take the canonical v5_clean demos (never modified). For the subset of demo states with min-clearance >3m / near-empty geometry, inject error-matched OPTIMIZED Gaussian noise into the v5_clean SUPERVISOR's actions, propagate one step to manufacture off-manifold states in that open regime, then relabel those manufactured states with the v5_clean supervisor's corrective action. This yields a DERIVED dataset, same ~10k order of magnitude, anchoring control behavior in the >3m regime — no online rollout, no curriculum (training density stays delta=0.04), no encoder/representation objective (this is pure BC-target coverage of the control trunk, distinct from d08)."
  - **Held identical across both arms:** "LIDAR-Attention + 3-step action-history (k=3) velocity BC student, core MLP (512,256,128), env V5, delta=0.04 training, the full six-density eval sweep, no value head, no shaping."
  - **SINGLE AXIS** = "presence/absence of the DART-augmented >3m-clearance coverage." (Comparison arm = the established d09 OFF baseline, no augmentation.)
  - **Coverage-fixed ABLATION arm** (required, kkanbu, verbatim): "hold the synthesized coverage volume FIXED but SHUFFLE the corrective relabels (or replace optimized error-matched noise with isotropic non-recovery noise of equal magnitude) — same support, broken recovery structure; if the lift survives, it was union-memorization of states, not an induced recovery circuit."
  - **Mechanistic coverage-vs-memorization PROBE** (required, kkanbu, verbatim): "I synthesize recovery coverage only for the interior clearance band (>3m down to, say, 1.5m), and I deliberately leave the tight-clutter band BELOW 1.5m clearance UNSYNTHESIZED entirely. The discriminating observation is in the eval sweep: delta=0.16 is the band whose typical inter-obstacle clearance falls BELOW my synthesized 1.5m floor, while delta=0.08-0.12 sit inside the synthesized support. If performance lifts at delta=0.08/0.12 (inside the synthesized clearance support) but delta=0.16 stays flat at ~69% — that's union-memorization... If instead delta=0.16 lifts WITHOUT my having synthesized any sub-1.5m coverage, the recovery behavior is invariant across the unsynthesized band — that's a genuine induced recovery circuit, not coverage of the gap. I make this sharp by measuring per-encounter recovery success conditioned on measured minimum-clearance bins, so I can read off exactly where competence stops and confirm it does NOT stop at the synthesized boundary."

- **Expected outcome** (kkanbu, verbatim): "I expect the OOD-tail composite to move from ~77.6 toward ~82-84 and delta=0.16 success from ~69% to ~76-80%, driven NOT by the inside-support bands but specifically by the sub-1.5m-clearance encounters at delta=0.16 — because if the mechanism is real, the recovery circuit generalizes below the clearance floor I ever trained it on. The mechanism reason: a compact invariant recovery competence, once induced, should transfer across densities almost for free; coverage of the gap was never the lever."

- **Expected falsification** (kkanbu, verbatim): "Hypothesis H about stream d09 is FALSIFIED if delta=0.16 success does not rise by >=+5pp over the ~69% OFF baseline AND the per-clearance-bin lift terminates AT the synthesized 1.5m support boundary (i.e., gains concentrate in the synthesized >1.5m bins while sub-1.5m encounters stay flat) — performance tracking the synthesized support rather than holding across the unsynthesized sub-1.5m band counts as falsification, since that is union-memorization, not an induced invariant circuit."

- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence):
  1. LIDAR only: student is LIDAR-Attention + action-history; DART perturbs supervisor ACTIONS and relabels with supervisor corrective actions; manufactured states observed via env LIDAR — no depth/camera/RGB. OK.
  2. Locomotion frozen: pure velocity BC student; joint-controller checkpoint untouched, no gradients into it. OK.
  3. Environment fundamentals fixed: derived dataset built from existing v5_clean delta=0.04 states; physics / 30x30 m room / obstacle-gen logic unchanged. OK.
  4. Evaluation pipeline fixed: uses the standard six-density sweep + fixed composite weighting; the per-clearance-bin probe is post-hoc stratification of the SAME sweep episodes, not a modified eval pipeline. OK.
  5. Training-data scale fixed: derived set is "same ~10k order of magnitude"; canonical v5_clean is NEVER modified (a derived/augmented dataset is explicitly allowed). OK.
  6. Core MLP (512,256,128) immutable: DART adds NO new module — it is pure BC-target data coverage; architecture identical across both arms. OK.
  7. Env = Go1NavigationForestEnvV5: stated explicitly; not V3/new variant. OK.
  8. No curriculum / no online OOD rollout: training density stays delta=0.04; the augmented dataset is FIXED across training steps (no per-step density schedule); DART is fully offline (one-step propagation from supervisor states + supervisor relabel — no student rollout, no OOD-density env rollout). OK.
  No violation flagged → no neutral clarifying iteration was required.

- **Anchor reference**: `null` — d09 is anchorless by program.md §12.6 (the bar is the `expected_falsification` clause). Confirmed verbatim by kkanbu in iteration 2. Matches ADR 0009 d08/d09 policy.

- **Source iteration**: [iteration_1.md](iteration_1.md) (category / motivation / concrete config / ablation) + [iteration_2.md](iteration_2.md) (probe / expected outcome / falsification / anchor_reference). The split is a max_tokens truncation, not two competing designs.

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | derived-coverage BC anchoring (DART-route) | Re-establish the d09 OFF baseline + a DART optimized-noise DERIVED dataset that anchors BC control behavior in the >3m..1.5m clearance band (sub-1.5m left UNSYNTHESIZED); single axis = presence/absence of that coverage; coverage-fixed ablation = shuffled relabels / isotropic noise; probe = per-clearance-bin recovery to test whether delta=0.16 (sub-1.5m) lifts despite no sub-1.5m synthesis. | filled |
