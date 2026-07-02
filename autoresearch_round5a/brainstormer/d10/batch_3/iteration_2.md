# Iteration 2 — Stream `d10`, Batch 3

## Prompt to kkanbu
Your previous answer was cut off mid-sentence at "Expected outcome: δ0.16 success should move — that's the band the lever targets. I expect". Please COMPLETE the remaining three fields, picking up exactly where you left off. Do not revise what you already said (tension resolved for (i); smooth inverse-TTC term `-k·(closing_speed/(range+ε))` with ε=0.2m, no hard indicator; ONE swept scalar k ∈ {0.25,0.5,1.0}; frozen pure_rl-B0 014959 restore recipe; decel-cap resolved as (c) diagnostic-only fall-rate guard).

Complete:
1. Expected outcome: which density should move, by how much vs the champion bar 87.28 (and vs d10's own ~84.3 lineage), and the mechanistic why (selectivity rescues true-conflict layouts without ruining winnable ones into falls).
2. Expected falsification — one sentence in the form "Hypothesis H about stream d10 is FALSIFIED if metric M does not move by Δ", as the TWO-SIDED per-density δ0.16 clause WITH the explicit fall-rate guard (δ0.16 rises ≥+4pp vs d10-B2 WITHOUT δ0.12 giveback, WITHOUT low-band δ0.01–0.08 regression, AND without the δ0.16 gain being bought in induced falls).
3. anchor_reference: the champion card_id string.

## kkanbu response
...the δ0.16 band to move, and only that band — that's the whole point of going smooth-and-gated instead of blunt. d10-B2 sat at the rescue/ruin balance point (~68 on δ0.16, fall-rate 5.7%) because the hard `-k·closing_speed·1[range<d_gate]` indicator braked winnable layouts into tip-over falls. The continuous `closing_speed/(range+ε)` form scales the penalty with actual time-to-contact, so it stays near-silent on open layouts and only bites when range collapses under positive closing speed — exactly the +0.094-vx 'charging-through' signature B1 found. So I expect δ0.16 success to rise to roughly 72–74 (≈+4–6pp vs B2's 68), pulling the composite from the ~84.3 d10 lineage up toward and possibly past the 87.28 champion bar IF the rescue carries clean — but I want to be honest that the failure-set overlap of 0.12 says ~68–70 is a balance point, not a fixed ceiling, so the gain is real only if the selectivity rescues true-conflict layouts WITHOUT converting winnable ones into falls. The low bands (δ0.01–0.08) should sit flat by construction, since the term is structurally near-zero where margins hold.

**Expected falsification**: The hypothesis that a smooth TTC-gated braking-commitment term produces a genuine density-invariant lift in stream d10 is FALSIFIED if δ0.16 success does not rise ≥+4pp vs d10-B2 at matched seeds — OR if that rise is bought back by a δ0.12 giveback, OR by any regression in the δ0.01–0.08 low band, OR if the δ0.16 fall-rate rises above B2's 5.7% (i.e. the success gain is purchased in induced braking-falls rather than in true rescues).

**anchor_reference**: "d10-B1"
[NOTE: kkanbu appended an uncertainty_reasoning flag that it was unsure which card_id is the champion and "extrapolating the anchor string"; this contradicts its turn-1 "the anchor is the champion ... scored against 87.28". Resolved in iteration_3.md.]

## Status
- Slot covered: yes (all fields now present; anchor_reference internally inconsistent — flagged for clarification)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none
- Open issue: anchor_reference string ("d10-B1") contradicts turn-1 champion-bar reasoning → neutral clarification needed
