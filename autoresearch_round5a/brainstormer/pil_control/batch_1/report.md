# Brainstormer Report — Stream `pil_control`, Batch 1

**Stream**: pil_control
**Batch**: 1
**Total iterations**: 2 (turn-1 proposal + turn-2 schema completion, same kkanbu session)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none existed)

> RE-FIRE: this supersedes the prior dispatch's infra-skip (kkanbu MCP was not
> exposed then). kkanbu is now reachable; profile `scientist` (ADR 0014) verified
> active before the first call; all calls `learn=False`, single reused session_id
> `e01917ec-34cc-4928-8504-7972474764e5`.

## Slot
- **Category**: training-time covariate-shift regularizer (no new data) — DART-style observation input-noise augmentation.
- **Motivation** (kkanbu, verbatim): "At high density the policy drifts off the demonstrator's state distribution, its predictions worsen, the error compounds, and the OOD tail collapses (70 at δ0.12, 62 at δ0.16). DART's mechanism is clean and legible — inject noise into the observation at training time so the policy is forced to learn recovery from off-manifold states it would otherwise never see, narrowing the covariate gap the demonstrator never covered." kkanbu took DART-style input-noise alone (not Stable-BC, not both) to keep the single mutation attributable: "bundling them would let 'the stability term did it' and 'the noise did it' both explain any lift, and I refuse a result I can't attribute mechanistically."
- **Concrete config** (kkanbu, verbatim): "B0 recipe held verbatim — core MLP [512,256,128] immutable, LIDAR attention encoder FIXED, action_history_len=0 (66D, k constant), Go1NavigationForestEnvV5, lr 1e-3 cosine, batch 1024, 1000 warmup. SINGLE mutation: at each training batch, add zero-mean Gaussian noise to the 66D observation input only, σ scaled per-feature by that feature's empirical std over v5_clean (so the LIDAR and proprioceptive channels are perturbed on comparable terms), at relative magnitude σ_rel = 0.10 of per-feature std. Noise on inputs only, targets untouched, no re-collection — pure augmentation of the fixed dataset, which §5 permits. Run 3 seeds, same early-stopping protocol as B0." (kkanbu noted that if sweeping it would be σ_rel ∈ {0.05, 0.10, 0.20}, but commits to σ_rel=0.10 as the point estimate for this single slot.)
- **Expected outcome** (kkanbu, verbatim): ID cells (δ0.01:99, 0.02:98, 0.04:92) "essentially untouched or move within ±1 … no ID sacrifice." OOD tail: "I expect δ0.12 to move from 70 to ~76–80 and δ0.16 from 62 to ~68–72 … an ~8-point lift on the two heaviest cells is what carries composite above 78.72." Composite estimate stated as "roughly 82–84" in turn 1, then revised to a more conservative "roughly 80–81 — a modest +1.5 to +2.5" in the turn-2 completion (both recorded verbatim; kkanbu's most recent figure is +1.5 to +2.5 → ~80–81). Recorded as-is per the no-decide rule.
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that DART-style per-feature input-noise augmentation (σ_rel=0.10) induces a density-invariant rather than density-memorized LIDAR circuit on stream pil_control is FALSIFIED if the OOD-tail composite_weighted does not move by at least +1.0 above the pil_control anchor across the 3 seeds."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item, in iteration_2.md). 1 LIDAR-only: noise perturbs existing 66D obs, no new modality. 2 loco frozen: BC updates student only. 3 env fundamentals: augmentation on dataset inputs, not env. 4 eval pipeline: standard six-density sweep unchanged. 5 data scale: augments fixed v5_clean.hdf5[:, :66], no re-collection/scale-up. 6 core MLP [512,256,128] held verbatim. 7 env = Go1NavigationForestEnvV5. 8 no curriculum: σ_rel=0.10 constant across all steps, no density schedule. No violation flagged → no remediation iteration needed.
- **Anchor reference**: `null` (paradigm stream, per ADR 0009 — scored against pil_control's own anchor at `state/anchors/pil_control.json`). kkanbu confirmed the comparator is pil_control's own anchor (78.72, non-provisional) and explicitly declined to borrow another stream's number — agreeing with the `null` field-policy.
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal) + [iteration_2.md](iteration_2.md) (schema completion + self-check)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | — | — | — |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | covariate-shift regularizer (no new data) | DART-style per-feature Gaussian input-noise aug (σ_rel=0.10) on fixed v5_clean.hdf5[:, :66], single mutation off B0 (k=0, LIDAR encoder fixed, core MLP fixed), 3 seeds, to lift the δ0.12/δ0.16 OOD tail above composite 78.72 | filled |
