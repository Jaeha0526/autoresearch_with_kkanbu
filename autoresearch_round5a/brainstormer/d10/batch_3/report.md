# Brainstormer Report — Stream `d10`, Batch 3

**Stream**: d10 (tuning within constraint)
**Batch**: 3
**Total iterations**: 3 (1 design + 1 completion of truncated answer + 1 neutral anchor-reference clarification)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in stream)

## Slot
- **Category**: targeted-selectivity reward reshaping (single-coefficient) — smooth inverse-TTC braking-commitment penalty.
- **Motivation** (kkanbu, verbatim): "B2 proved the penalty is REAL but UNTARGETED — at δ0.16, raising k drove collisions monotonically down (40→13%) but FALLS monotonically up (1→19%), success FLAT ~68. That's a rescue/ruin balance point, not a coverage wall, and the giveback hides in falls, exactly as I flagged. So the form must become SELECTIVE on the conflict signal itself."
- **Concrete config** (kkanbu, verbatim): "replace B2's blunt `-k·closing_speed·1[range<1.0m]` with a smooth inverse-TTC term `-k · (closing_speed / (range + ε))`, i.e. penalty ∝ inverse-TTC with a fixed ε (say 0.2m) to bound it near contact and NO hard distance indicator — the exponential/smooth proximity gating replaces the cliff at 1.0m so the term fires graded on conflict severity, not a binary range trip. ONE swept scalar = k, the selectivity coefficient, piloted over a small range bracketing B2's peak (k ∈ {0.25, 0.5, 1.0}, refine after the 1-seed pilot). Everything else frozen at the pure_rl-B0 014959 restore recipe, restore-continuation as in B1/B2." Decel-cap resolution (verbatim): "I resolve it as (c) — DIAGNOSTIC-only fall-rate guard. The websearch is right that a jerk/decel bound is a NEW control mechanism and violates tuning-by-negation; I won't smuggle in a second knob. The smooth inverse-TTC form is itself the over-braking guard by construction (it ramps the penalty gradient rather than slamming it at a threshold), and the loco-controller's absorbable budget enters only as the measured fall-rate threshold in the falsifier, not as a tunable."
  - **Strategic tension resolution (kkanbu, verbatim)**: "I resolve it for (i): B3 grinds the inverse-TTC lever on d10's OWN pure_rl PPO lineage and scores it against the champion bar 87.28, rather than re-targeting a hyperparameter of the DAgger distillation champion. ... the inverse-TTC reward-shaping term is a PPO objective lever — it has no meaning inside a BC/DAgger distillation loss. Bolting a closing-speed reward term onto a distillation objective would BE a new mechanism on that lineage, which tuning-by-negation forbids. ... The anchor is the champion; the recipe stays mine."
- **Expected outcome** (kkanbu, verbatim): "I expect δ0.16 success to rise to roughly 72–74 (≈+4–6pp vs B2's 68), pulling the composite from the ~84.3 d10 lineage up toward and possibly past the 87.28 champion bar IF the rescue carries clean — but I want to be honest that the failure-set overlap of 0.12 says ~68–70 is a balance point, not a fixed ceiling, so the gain is real only if the selectivity rescues true-conflict layouts WITHOUT converting winnable ones into falls. The low bands (δ0.01–0.08) should sit flat by construction, since the term is structurally near-zero where margins hold."
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that a smooth TTC-gated braking-commitment term produces a genuine density-invariant lift in stream d10 is FALSIFIED if δ0.16 success does not rise ≥+4pp vs d10-B2 at matched seeds — OR if that rise is bought back by a δ0.12 giveback, OR by any regression in the δ0.01–0.08 low band, OR if the δ0.16 fall-rate rises above B2's 5.7% (i.e. the success gain is purchased in induced braking-falls rather than in true rescues)."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence below). No flag raised; tuning-by-negation second-knob risk pre-empted by kkanbu's own (c) resolution.
  1. *Perception LIDAR-only* — `closing_speed` and `range` are derived from the LIDAR nearest-beam (same source as B2's `min_beam_range` / closing-speed); no depth/camera/RGB introduced — OK.
  2. *Locomotion frozen* — a navigation-side PPO reward term only; no gradients into the joint controller, and the decel-cap is explicitly demoted to a diagnostic-only guard (NOT a control mechanism), so nothing touches the frozen loco checkpoint — OK.
  3. *Environment fundamentals fixed* — restore-continuation in the same env; no physics / room / obstacle-generation change — OK.
  4. *Evaluation pipeline fixed* — unchanged six-density sweep + fixed composite weighting; only the reward term changes; falsifier reads the standard per-density metrics — OK.
  5. *Training-data scale fixed* — pure_rl PPO restore-continuation uses no demo dataset and no scale-up; ~10k-scale order untouched — OK.
  6. *Core MLP (512,256,128) immutable* — reward-only change; no architecture / aux-module change — OK.
  7. *Env = Go1NavigationForestEnvV5* — inherited from the pure_rl-B0 014959 restore recipe (V5); not V3, not a new variant — OK.
  8. *No curriculum* — trains at fixed δ=0.04; k is a constant reward coefficient (not scheduled across training steps), no density / room / reward-weight ramp within a run — OK.
  - *Tuning-by-negation (§12.7)*: reshapes the FORM of an EXISTING reward-shaping term (B2 already added a closing-speed penalty; B3 swaps its hard `1[range<1.0m]` gate for the smooth inverse-TTC form), with a single swept scalar k and NO new loss objective and NO new control mechanism (decel-cap declined as a knob) — within "reward structure is a free RL knob (§5)" and not a "new loss." OK.
- **Anchor reference**: "d07-B1" (the cross-stream champion card_id; bar = its composite 87.28 ± 0.56, the lower of the d07-B1 / d11-B2 tie). Resolved in iteration 3 after kkanbu mis-stated "d10-B1" in iteration 2; kkanbu confirmed "d10-B1 ... is just d10's own tuned card, not the cross-stream champion" and intended the champion bar all along.
- **Source iteration**: [iteration_1.md](iteration_1.md) (design + tension resolution + config), [iteration_2.md](iteration_2.md) (expected outcome + falsification), [iteration_3.md](iteration_3.md) (anchor_reference resolution).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | — | — | — |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | targeted-selectivity reward reshaping (single-coefficient) | Replace B2's hard-gated closing-speed penalty with a smooth inverse-TTC term `-k·(closing_speed/(range+ε))`, ε=0.2m, sweep the single scalar k∈{0.25,0.5,1.0} on the frozen pure_rl-B0 014959 restore recipe; decel-cap demoted to a diagnostic-only fall-rate guard; two-sided δ0.16 + fall-rate falsifier; re-target champion d07-B1 (87.28). | filled |
