# Brainstormer Report — Stream `d10`, Batch 4

**Stream**: d10 (tuning within constraint; re-targets cross-stream champion per §12.7 / ADR 0012)
**Batch**: 4
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in d10)
**kkanbu**: profile `scientist`, learn=false, session `0fa6f50f-2623-409a-832a-35d2311f6d54`, 0 unreachable events

## Slot
- **Category**: Tuning-by-negation on the cross-stream champion — DAgger correction-DEPTH sweep (single existing scalar) of the d07-B1 armA privileged-teacher → LIDAR-student distillation; density-coverage-fixed control; two-sided δ-band + fall-rate falsifier.
- **Motivation** (kkanbu, verbatim core): "deeper student-driven correction lets the student visit and recover from more of its OWN compounding covariate-shift states near contact (which is exactly where the δ0.16 tail is — high closing speed at minimum clearance), without the brittle teacher-distribution memorization being the only signal. ... this is the cleanest density-invariance test in the menu because — per immutable #8 — every rollout stays byte-fixed at δ=0.04. Density coverage does NOT change; only correction DEPTH at the SAME density changes. So any δ0.16 lift cannot be a memorized union of densities — it has to be a genuinely more-invariant circuit." Prior is explicitly modest (three reward knobs already exhausted; B3 part-7 located the bottleneck in the distillation/density-invariance line, not the reward) — this is "the cheapest existing-scalar probe of exactly that line."
- **The exact knob**: DAgger **correction depth `rounds`**, sweep grid **{8 (champion), 16, 24}**. kkanbu's legality statement (verbatim): "a genuine existing armA scalar — it's literally a builder-chosen DAgger hyperparameter, no new loss, no new module, core MLP untouched." (Confirmed against d07-B1 build_notes: `rounds=8` is one of the builder-chosen DAgger hyperparameters of the armA recipe.)
- **Concrete config** (kkanbu, verbatim): "identical to armA byte-for-byte — same teacher checkpoint, rollout_envs=256, horizon=256, bc_steps/round=4000, batch=512, lr=1e-3 cosine warmup=1000, buffer_cap=600k, k=3, same single shared buffer, same β hard-switch (round-0 teacher / rounds-1+ student), ALL rollouts at δ=0.04 — only `rounds` varies across {8,16,24}. Note buffer_cap is held fixed deliberately: if I let the buffer grow with rounds I'd confound depth with coverage-volume, so the fixed cap keeps the density-coverage control honest." (The density-coverage-FIXED control = the byte-fixed δ=0.04 rollouts + fixed buffer_cap across all three arms.)
- **Expected outcome** (kkanbu): δ0.16 success rises "meaningfully (target ~+4pp toward ~78)" with the composite clearing the **87.28** champion bar — but ONLY if the rescue does not reappear as falls (armA falls ≤1.3% at every density today; the frozen ~9 m/s² controller cannot absorb a hard brake, so any fall-rate breakout is a fake lift, per the d10-B2 lesson).
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that deeper DAgger correction depth (rounds 8→24) induces a density-invariant δ0.16 lift in stream d10 is FALSIFIED if, under the density-coverage-fixed control (all rollouts byte-fixed at δ=0.04, buffer_cap held constant), δ0.16 success does not rise by ≥+4pp, OR the lift is given back at δ0.12, OR any δ0.01–0.08 band regresses, OR the δ0.16 fall-rate climbs above the champion's ≤1.3% (a rescue that returns as falls)."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in iteration_1.md), plus the tuning-by-negation rule (existing DAgger scalar `rounds`, no new loss/paradigm/architecture). Load-bearing point: #8 holds because density is byte-fixed at δ=0.04 across all rounds; `rounds` is an optimization-side correction-depth count, not a density schedule. #5 holds because buffer_cap=600k is held fixed across {8,16,24}, bounding the BC training set at the same order of magnitude. No violation flagged → no neutral correction iteration needed.
- **Anchor reference**: `d07-B1` (the current cross-stream champion = armA, 87.28 ± 0.56, 3-seed complete; per §12.7 later-batch tuning re-targets the current champion; bar = that card's composite). d07-B3 tau_1p5=93.28 is single-seed-only and NOT promoted, so it is not the bar.
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d10-B1/B2/B3 all `reopen_candidate: false`) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | DAgger correction-depth tuning of champion d07-B1 armA | Sweep the existing DAgger scalar `rounds` ∈ {8,16,24} (no new loss/arch), all rollouts byte-fixed at δ=0.04 with buffer_cap fixed = density-coverage-fixed control; pass iff δ0.16 rises ≥+4pp with no δ0.12 giveback, no δ0.01-0.08 regression, and δ0.16 fall-rate ≤1.3%. | filled |

## Resolution of the central tension (existing-knob vs re-architecting)
The websearch's literal named knob — a "representation-matching weight" / "dial privileged content down toward a latent" — is **ILLEGAL for d10**. The champion armA recipe has NO representation-matching loss and NO aux head: armA distills the teacher's ACTIONS via pure BC. The only representation head that ever existed (APRL) was **armB**, which is both FALSIFIED (Δ=−11.54, it HURT) and an ARCHITECTURAL module. Adding a representation-matching loss term, or re-introducing/reweighting that head, would be a NEW LOSS or NEW ARCHITECTURE — forbidden by §5 tuning-by-negation. kkanbu confirmed this verbatim and refused to "smuggle it in under a different name." Instead it selected the genuine existing DAgger scalar that proxies the SAME mechanism the websearch reaches for ("how much on-policy correction the student gets vs how much it memorizes the teacher's δ=0.04 distribution"): the **correction depth `rounds`** (the count of student-driven DAgger correction iterations — the only part of armA that generates genuine on-policy corrective queries). This keeps the slot strictly inside tuning-by-negation while testing the density-invariance line that d10-B3's part-7 pointed to.
