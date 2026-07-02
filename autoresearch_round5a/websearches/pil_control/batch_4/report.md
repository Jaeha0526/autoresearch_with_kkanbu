# Websearch Report — Stream `pil_control`, Batch 4

**Stream**: pil_control
**Batch**: 4
**Total iterations**: 2 (kkanbu returned ENOUGH on turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 4 (2 succeeded — 2605.22493, 1706.04599; 2 recovered from snippet — 2408.17355 PDF binary, Springer 10.1007/s10994-021-05946-3 auth-gated redirect)
**Cap hit**: no (closed on ENOUGH at turn 2 of 5)
**kkanbu**: profile `scientist`, all calls `learn=False`, session `550d794b-7942-41cc-879f-ceb0a829d7e4`. 0 unreachable events.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 topics; topic 1 carried a bundled follow-on phrasing folded into Term 1 — no truncation):
- multimodal behavior cloning inference-time decoding mode collapse (+ "categorical policy sampling vs argmax vs mode-covering decode navigation")
- neural network classifier calibration entropy vs temperature scaling
- aleatoric vs epistemic uncertainty distinguishing ambiguity from ignorance

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: DIRECT-HIT paper formalizes the exact two failure modes B4 wants to separate (mode-selection/arbitration vs coverage/perception) and proposes entropy as diagnostic — but with the OPPOSITE mapping to the B4 plan. Plus a training-free commitment-consistent test-time decode (Bidirectional Decoding) and evidence that plain SAMPLING beats argmax by 5-15 pts. [cite: https://arxiv.org/pdf/2605.22493 ; https://arxiv.org/pdf/2408.17355]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: modern nets overconfident → raw softmax entropy unreliable; temperature scaling recalibrates confidence WITHOUT changing argmax. Must calibrate before stratifying. [cite: https://arxiv.org/pdf/1706.04599]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: aleatoric(ambiguity)/epistemic(ignorance) axis maps cleanly to Q1, but a single softmax entropy CONFLATES the two — separation needs decomposition (ensembles/MI), not one forward pass. [cite: https://link.springer.com/article/10.1007/s10994-021-05946-3]

### Turn 2 — kkanbu ENOUGH
Reported the three resolutions back and explicitly surfaced the entropy-mapping inversion (2605.22493 vs the B4 plan). kkanbu closed with ENOUGH ([verbatim in iteration_2.md](iteration_2.md)): refused to resolve the inversion by cherry-picking; noted a single softmax entropy conflates aleatoric/epistemic so NEITHER mapping is trustworthy until temperature-scaled AND decomposed; committed the B4 shape = temperature-scale → decompose entropy → test commitment-consistent SAMPLING (training-free) for a per-stratum double dissociation.

## Citations summary (deduplicated, verified URLs)
- [arXiv 2605.22493] "Understanding Multimodal Failure in Action-Chunking Behavioral Cloning" — formalizes mode-selection/arbitration vs coverage/perception failures; entropy diagnostic with mapping high-entropy→coverage, low-entropy-wrong→mode-selection (INVERTS B4 plan) — https://arxiv.org/pdf/2605.22493 — iter 1 term 1 (WebFetch succeeded)
- [arXiv 2408.17355] "Bidirectional Decoding: Improving Action Chunking via Guided Test-Time Sampling" — training-free test-time decode; backward-coherence (commitment consistency) + forward contrast; no new loss — https://arxiv.org/pdf/2408.17355 — iter 1 term 1 (PDF binary; abstract/snippet-level)
- [arXiv 2502.12371] "IMLE Policy: Fast and Sample Efficient Visuomotor Policy Learning" — captures all modes without mean-collapse but is a rearchitecture (already REJECTED for attribution cleanliness) — https://arxiv.org/pdf/2502.12371 — iter 1 term 1
- [Guo et al. 2017, arXiv 1706.04599] "On Calibration of Modern Neural Networks" — nets overconfident; raw softmax entropy unreliable; temperature scaling recalibrates without changing argmax — https://arxiv.org/pdf/1706.04599 — iter 1 term 2 (WebFetch succeeded)
- [arXiv 2207.06211] "Sample-dependent Adaptive Temperature Scaling for Improved Calibration" — per-sample temperature learned as function of prediction entropy — https://arxiv.org/pdf/2207.06211 — iter 1 term 2
- [Hüllermeier & Waegeman 2021, Springer ML 10.1007/s10994-021-05946-3] "Aleatoric and epistemic uncertainty in ML: an introduction" — canonical ambiguity(aleatoric)/ignorance(epistemic) definitions + decomposition need — https://link.springer.com/article/10.1007/s10994-021-05946-3 — iter 1 term 3 (auth-gated; snippet-level)
- [Fox & Ülkümen] "Distinguishing Two Dimensions of Uncertainty" — two-dimension ambiguity/ignorance framing — https://www.stat.berkeley.edu/~aldous/157/Papers/Fox_Ulkumen.pdf — iter 1 term 3
- [Emergent Mind] "Aleatoric and Epistemic Uncertainties" — overview (epistemic reducible, aleatoric not) — https://www.emergentmind.com/topics/aleatoric-and-epistemic-uncertainties — iter 1 term 3

## Dead ends
- WebFetch on arXiv 2408.17355 (Bidirectional Decoding) returned a 4.1MB binary PDF the reader could not parse → content recovered from the search snippet + known abstract; flagged abstract-level, not full-text (treat the backward-coherence/forward-contrast decode mechanics as directional).
- WebFetch on the Springer Hüllermeier article 303-redirected to a Springer auth endpoint (gated) → aleatoric/epistemic content recovered from the (rich) search snippet; the specific decomposition-method claim ("single softmax entropy conflates both; needs ensemble/MI") is snippet/abstract-level.
- No search for a paper that AGREES with the B4 plan's entropy mapping — kkanbu explicitly declined this as "neat-filing," choosing to sit inside the contradiction.

## For the brainstormer
- **The B4 diagnostic core is field-validated, but its central STRATIFIER needs hardening.** Reading the categorical bin posterior and stratifying residual δ0.16 collisions by entropy is the right instinct, but raw softmax entropy is (a) miscalibrated on overconfident nets (Guo 2017 → temperature-scale first, which does NOT move the argmax decision so it stays a pure diagnostic overlay) and (b) conflates aleatoric vs epistemic (Hüllermeier 2021 → a single forward-pass entropy cannot by itself tell "genuinely bimodal / ambiguous" from "confidently ignorant"; decomposition via an ensemble or mutual-information estimate is what actually separates ambiguity from ignorance). Propose: **temperature-scale + decompose (ensemble/MI) BEFORE hanging any arbitration-vs-perception attribution on entropy.**
- **The entropy→failure-mode mapping is CONTESTED and may be INVERTED from the B3-card plan.** arXiv 2605.22493 (action-chunking BC, the single most on-target paper) formalizes exactly the two modes B4 targets and reports **high entropy → coverage/perception**, **low entropy + wrong → mode-selection/arbitration** — the reverse of "high-entropy→arbitration, low-entropy→perception." kkanbu found this mechanistically plausible once combined with overconfidence (a low-entropy-but-wrong policy is confidently committing to the wrong mode = arbitration). **Do NOT hardcode the mapping direction in the card; make validating it an explicit, measured deliverable** (this is the anomaly kkanbu wants sat-inside, not filed away).
- **Legal decode lever is confirmed and preferred (no §5 risk).** Two training-free, test-time decodes both keep the frozen core + single-axis cleanliness: (1) plain categorical **SAMPLING** instead of argmax (field evidence: recovers 5-15 pts; ~1/3 of greedy errors are present-but-invisible modes); (2) **Bidirectional-Decoding backward-coherence** (arXiv 2408.17355) — sample multiple chunks, select by consistency with the previously committed action = commitment-consistency at DECODE with NO new loss. Either is a legal single-lever mutation.
- **§5 boundary to carry into the card**: a sampling / backward-coherence DECODE change = legal (no new training loss, core MLP untouched). A **commitment-consistency LOSS term** = the §5 / clean-attribution risk (it mutates the objective, not just the decoder) — surface it as such if the brainstormer proposes it; kkanbu prefers the decode-side control precisely because it strips the "just saw more variety" confound.
- **kkanbu's committed B4 experiment shape (verbatim intent)**: temperature-scale the posterior → decompose entropy (ensemble or MI) to split aleatoric(ambiguity) from epistemic(ignorance) → test whether commitment-consistent SAMPLING recovers the present-but-invisible-mode errors *specifically in the aleatoric stratum* and does NOTHING for the epistemic/bad-LIDAR stratum. Success criterion is a **mechanistic DOUBLE DISSOCIATION per failure mode**, not a composite move. Promoted tools `commitment_representation_signature.py` and `density_robust_commitment_falsifier.py` are the natural substrate for the commit-step posterior logging.
- **Diagnostic-vs-intervention split**: persisting/reading logits, temperature scaling, entropy decomposition, and the stratification are all DIAGNOSTIC (legal, cheap). The only behavior-changing lever is the decode swap (argmax→sampling / backward-coherence), which is also legal. This keeps B4 a clean single-axis story if framed as "same trained categorical head, decode changed" rather than "head + loss changed."
