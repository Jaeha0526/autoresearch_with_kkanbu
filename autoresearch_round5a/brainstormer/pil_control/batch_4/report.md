# Brainstormer Report — Stream `pil_control`, Batch 4

**Stream**: pil_control
**Batch**: 4
**Total iterations**: 3 (turn 2 was a context-less continuation kkanbu declined to fabricate; re-grounded in turn 3)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist in this stream)
**kkanbu unreachable events**: 0
**Profile**: scientist | all calls `learn=False` | session `2d6b737b-08a5-47ae-aab1-643502ef2b0c`

## Slot
- **Category**: diagnostic-mechanism / decode-time-intervention (no training-loss change)

- **Motivation** (verbatim): "B3 confirmed the mechanism I most cared about — representation→timing→outcome, argmax categorical snaps to one ±0.75 mode and holds. But the residual ~19% δ0.16 collisions are the anomaly I refuse to file away neatly: only ~27% are hedge-preceded, so the categorical head does NOT fix them and I can't yet explain them within my framework. That's exactly my falsifier-trigger. The whole point is to find the cheapest reliable route to knowing WHAT this residual is — not to buy a number. So I want a pure diagnostic overlay plus a decode-time lever that costs no new loss and no architecture change, and I want the entropy→failure-mode mapping to be an empirical DELIVERABLE, not an assumption I cherry-pick to agree with the B3 card."

- **Concrete config** (verbatim, kkanbu's words; the full recipe is a diagnostic overlay + one decode arm on the FROZEN B3 categorical seeds — NO retrain):
  - **(i) PERSIST LOGITS.** Re-run the six-density eval on the three FROZEN B3 categorical seeds (no retrain) with logit-dumping on: per-timestep pre-softmax logits for the vyaw dim on every δ0.16 rollout, tagged by outcome (collision/timeout/success) and by whether a hedge preceded. This is the one thing B3 didn't do (bimodality was inferred, not read) — everything else about the deployed policy is held identical.
  - **(ii) TEMP-SCALING.** Fit a single scalar T per seed by NLL minimization on a held-out validation slice of the demo distribution (Guo 2017), applied post-hoc to the persisted logits ONLY. Confirm-and-log that argmax(logits/T)==argmax(logits) for every eval step — it must, since a positive scalar can't reorder logits. Diagnostic overlay; deployed argmax policy unchanged.
  - **(iii) DECOMPOSITION.** Ensemble MI (BALD-style): treat the 3 frozen B3 seeds as the ensemble. Total predictive entropy of the mean categorical = aleatoric+epistemic; expected entropy of individuals = aleatoric; mutual information (total − expected) = epistemic. TRAIN NOTHING NEW — reuse the exact three seeds B3 already produced. Aleatoric-high = genuinely bimodal ±0.75 (mode-selection). Epistemic-high (seeds disagree) = confidently-ignorant/bad-LIDAR pocket.
  - **(iv) DECODE LEVER.** Plain categorical SAMPLING on the deployed single-seed head as an added arm: draw vyaw bin ~ softmax(logits) (T=1, NOT temp-scaled — temp-scaling is diagnostic only), argmax elsewhere. Sample once per step. Bidirectional-Decoding held in reserve for B5 — one lever per slot keeps trials comparable.
  - **(v) STRATIFICATION + DOUBLE DISSOCIATION.** For each residual δ0.16 collision, take the pre-collision window of persisted, temp-scaled vyaw logits and label against the BALD split: ALEATORIC-stratum = high total predictive entropy driven by aleatoric (bimodal ±0.75 mass) with LOW mutual information (all 3 seeds agree it's a genuine two-mode fork; the head picked the wrong prong). EPISTEMIC-stratum = high mutual information (seeds disagree) regardless of any single seed's confidence = the confidently-ignorant/bad-LIDAR pocket. Cutoffs = the MI distribution's own quantiles, not a magic number. DOUBLE DISSOCIATION = the crossing under the sampling arm: sampling should RESCUE the aleatoric stratum (lets the head escape the wrong committed prong, converting committed-wrong-turn collisions into recoveries) while leaving the epistemic stratum flat-or-slightly-WORSE (sampling a bad posterior just adds variance to an already-wrong belief). If sampling instead helps epistemic and not aleatoric, the dissociation fails and the mode-selection reading is wrong.
  - **(vi) MAPPING DIRECTION AS DELIVERABLE.** Do not assume the direction; read it off the joint (entropy-type × failure-outcome) table from persisted logits tagged by outcome. Correlate, per collision, temp-scaled total entropy AND the aleatoric/epistemic MI split against failure type (committed-wrong-turn vs blind-pocket). Resolver of B3-plan vs arXiv 2605.22493 = which axis the wrong-side committed turns load on: if they are predominantly LOW-total-entropy-but-wrong (unimodal-confident-wrong) they are mode-selection/arbitration per 2605.22493 (REVERSE of the old B3 guess); if they load on HIGH entropy they vindicate the B3 card. The deliverable is that signed loading, per-stratum, not cherry-picked.
  - **Differs from B3**: adds eval-time logit persistence + post-hoc temp-scaling + BALD MI decomposition (all diagnostic) + one categorical-SAMPLING decode arm. **Held from B3**: the trained categorical head, all three seeds, obs contract, env, six-density eval. NO retrain, NO new loss, core MLP untouched.

- **Expected outcome** (verbatim): "I predict the aleatoric stratum is the minority but sampling-tractable slice, and sampling moves the δ0.16 collision rate down by roughly +2 to +4pp — recovered mostly out of the ~73% non-hedge-preceded committed-wrong-turn collisions, NOT the ~27% hedge cases the head already handles. The epistemic stratum stays flat-to-worse under sampling. Signature: sampling × aleatoric = clear improvement; sampling × epistemic ≈ 0 or negative — a clean crossing. On direction I expect 2605.22493 to win (committed-wrong-turns are low-entropy-confidently-wrong = mode-selection), reversing the B3-card guess."

- **Expected falsification** (verbatim): "Hypothesis H about stream pil_control is FALSIFIED if categorical sampling produces no differential rescue across the two strata — i.e. if the aleatoric and epistemic strata respond statistically indistinguishably to sampling — because then the residual δ0.16 collisions are not separable into mode-selection vs perception failures by this posterior read, and my double-dissociation framing of the anomaly does not hold."

- **Immutables self-check**: PASS — all 8 §5 immutables respected, with positive evidence:
  1. LIDAR only — reuses B3's 66D base+LIDAR obs, no camera/depth added.
  2. Locomotion frozen — B4 is eval-only + a decode arm; loco checkpoint untouched.
  3. Environment fundamentals fixed — same env/physics/room; δ0.16 is a sweep target, not an env change.
  4. Evaluation pipeline fixed — same six-density sweep + fixed composite; logit-dumping is a passive side-output, sampling changes only the decode rule (a §5-permitted decode change), sweep/weighting unchanged.
  5. Training-data scale fixed — reuses v5_clean; T fit on a held-out slice of the SAME demo distribution; no new/10× data.
  6. Core MLP (512,256,128) immutable — reuses the frozen B3 categorical head (already-sanctioned aux output); ensemble reuses existing seeds and trains nothing; sampling is decode-time.
  7. Env = Go1NavigationForestEnvV5 — unchanged.
  8. No curriculum — B4 does NO policy training (frozen seeds); T-scaling is a post-hoc scalar, no density schedule.
  Per-lever ruling by kkanbu (verbatim intent): (a) logits+temp-scale+decomposition = LEGAL (diagnostic; temp-scale argmax-preserving); (b) categorical SAMPLING = LEGAL (decode-time, no loss/arch change); (c) Bidirectional-Decoding = LEGAL in principle but HELD OUT of B4 (reserved for B5, one-lever discipline); (d) ensemble via REUSE of the 3 frozen B3 seeds = LEGAL, but TRAINING fresh copies would be ILLEGAL (new trained modules = architecture/training change); (e) commitment-consistency LOSS term = ILLEGAL (new training-loss term, the §5-prohibited risk). No violation surfaced → no corrective iteration needed.

- **Anchor reference**: `null` — confirmed by kkanbu. pil_control is a paradigm stream; per anchor policy anchor_reference = null (B3 also used null). The bar is the `expected_falsification` clause (the differential-rescue double dissociation); the B3 categorical baseline (composite 85.87) is reference context only.

- **Source iteration**: [iteration_3.md](iteration_3.md) (fields v-vi, outcome, falsification, legality, anchor) building on [iteration_1.md](iteration_1.md) (category, motivation, config i-iv).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | diagnostic-mechanism / decode-time-intervention | On the FROZEN B3 categorical seeds: persist eval logits → temp-scale (argmax-preserving) → BALD ensemble-MI split of residual δ0.16 collisions into aleatoric (bimodal, wrong-prong) vs epistemic (seeds disagree, bad-LIDAR) → add a categorical-SAMPLING decode arm → test a per-stratum DOUBLE DISSOCIATION (sampling rescues aleatoric, does nothing/worse for epistemic), with the entropy→failure-mode mapping DIRECTION measured as a deliverable (not assumed). No retrain, no new loss. | filled |
