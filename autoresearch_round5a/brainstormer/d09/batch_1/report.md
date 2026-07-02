# Brainstormer Report — Stream `d09`, Batch 1

**Stream**: d09
**Batch**: 1
**Total iterations**: 2 (turn 1 = full proposal, truncated at max_tokens; turn 2 = continuation of the 3 remaining fields)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)
**kkanbu**: REACHABLE; profile `scientist`; learn=False; single reused session `a3c70c78-355f-44b7-8770-b299b1f4ad6f`. 0 unreachable events.

## Slot
- **Category**: predictive-local-geometry-aux / occluded-occupancy-completion
- **Motivation** (kkanbu, verbatim): "the cheapest reliable route to a density-invariant competence is the right training objective, not extra capacity or data coverage ... at δ=0.04 the LIDAR-Attention baseline learns a density-conditioned bias — it memorizes 'what sparse returns feel like.' When you push to 0.08–0.16, returns crowd and occlude, and that learned bias is off-distribution. Forcing the auxiliary head to PREDICT occluded/local obstacle geometry from the partial LIDAR return makes the network build a structural model of obstacles-as-geometry rather than obstacles-as-density-statistics. That structural prior is what should transfer when density goes up, because the geometry of a single obstacle is invariant to how many of them there are. Critically — and to honor the d08 distinctness constraint — this is NOT a density-invariant or reweighted encoder."
- **Concrete config** (kkanbu, verbatim): "Predictive target — occluded/short-horizon LIDAR-occupancy completion. From the current LIDAR scan, mask a held-out angular sector (and/or predict the next-step occupancy ring, ATPPNet-style, but at the FIXED δ=0.04 only — no rollout at OOD densities), and have the aux head reconstruct the occupancy of the masked/occluded region. Aux head — a small predictive decoder (~2-layer MLP, e.g. 128→128→occupancy-ring-bins) reading off the frozen-core penultimate (128) representation; core MLP (512,256,128) stays immutable, head sits around it. Host trainer — same trainer as the LIDAR-Attention + action-history baseline; I add the auxiliary loss (binary occupancy / smooth-L1 on occupancy logits) with a single loss weight λ≈0.1–0.3 ... What differs from baseline: ONLY the predictive auxiliary objective. Same LIDAR-Attention front end, same action-history input, same param count. ... the OFF arm keeps the IDENTICAL auxiliary-head parameters and the same latent width — the head still exists and still maps to outputs, but its predictive objective is detached (λ=0, or the head trained on a shuffled/uninformative target). Representational slack held fixed."
- **Expected outcome** (kkanbu, verbatim): "The six-density weighted composite should rise, and the movement must be concentrated in the OOD tail (densities 0.08–0.16) rather than smeared across the in-distribution densities ... on the order of a several-point composite gain driven almost entirely by the dense-density slots, not a uniform lift ... If the gain shows up uniformly across all six densities, that's not invariance — that's just a generally better policy." (Anchorless: no paradigm-anchor delta pinned by design.)
- **Expected falsification** (kkanbu, verbatim): "Hypothesis H about stream d09 is FALSIFIED if metric M (the OOD dense-density composite over 0.08–0.16, predictive head ON vs OFF with param count and everything else held fixed) does not move by Δ (a clear positive shift beyond run-to-run noise across the seed staging)."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence):
  1. LIDAR only: aux input AND target are LIDAR occupancy rings; no depth/camera/RGB introduced — OK.
  2. Locomotion frozen: aux sits around the navigation core; no gradients into the joint-controller checkpoint — OK.
  3. Env fundamentals fixed: masking an angular LIDAR sector is a self-supervised target; physics / 30×30 room / obstacle-gen untouched — OK.
  4. Eval pipeline fixed: scored on the six-density composite; only target density varies — OK.
  5. Data scale fixed: reuses existing ~10k-scale data at δ=0.04, no 10× scaleup, no regen — OK.
  6. Core MLP immutable: head reads off the penultimate (128) of the immutable (512,256,128) core; core untouched, head is auxiliary — OK.
  7. Env = V5: modifies the existing V5 LIDAR-Attention + action-history baseline; no env swap — OK.
  8. No curriculum: kkanbu explicitly constrained next-step occupancy prediction "at the FIXED δ=0.04 only — no rollout at OOD densities"; training density never schedules; OFF/ON toggle is an optimization-objective change, not a distribution schedule — OK.
  No violation flagged; no additional neutral iteration was needed.
- **Anchor reference**: null (d09 is anchorless by construction — ADR 0009 / program.md §12.6). Confirmed verbatim by kkanbu turn 2: "null — confirmed. d09 is anchorless; the bar is the falsification clause itself, not any paradigm mean."
- **Source iteration**: [iteration_1.md](iteration_1.md) (category/motivation/config) + [iteration_2.md](iteration_2.md) (expected outcome / falsification / anchor_reference)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — batch 1, no prior d09 cards) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | predictive-local-geometry-aux / occluded-occupancy-completion | Capacity-matched A/B: add an occluded-LIDAR-occupancy-completion predictive aux head (128→128→occupancy-bins off the frozen-core penultimate, λ≈0.1–0.3) to the LIDAR-Attention + action-history baseline; OFF arm keeps identical head params (λ=0 / shuffled target); falsifier = OOD dense-density composite (0.08–0.16) MUST move ON vs OFF. | filled |
