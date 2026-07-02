# Brainstormer Report — Stream `d09`, Batch 5

**Stream**: d09 (totally-new-idea / paradigm-discovery; anchorless per §12.6)
**Batch**: 5
**Total iterations**: 1 (kkanbu committed a complete, on-axis proposal on turn 1; no clarification needed)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none — B1/B2/B3/B4 all `reopen_candidate: false`)
**kkanbu unreachable events**: 0 (profile=scientist verified active; session 5ca0edb6 reused; learn=False)

## Slot
- **Category** (kkanbu): synthesis-operator-swap / reverse-dynamics coverage.

- **Motivation** (kkanbu, verbatim): "B4 proved harm was intrinsic to the augmentation, not to coverage; B5 tests whether a history-PRESERVING operator that places the *state* off-manifold in the open band (rather than perturbing action-history) lets the supervisor demonstrate commit-from-drift with native damping intact." Framing (verbatim): "B4 didn't falsify *coverage* — it falsified DART as a *delivery method*… So the single axis for B5 is the SYNTHESIS OPERATOR, holding the >1.5m coverage volume fixed and sub-1.5m UNSYNTHESIZED as the generalization falsifier. That sub-1.5m floor is non-negotiable for me — it's the deliberate constraint that strips the 'it just saw enough coverage' explanation, so any survival below the synthesized band has to come from a genuinely committed-from-drift competence, not memorized rows."

- **Concrete config** (kkanbu, verbatim): "From canonical v5_clean (UNMODIFIED), for open-band states (>1.5m clearance) displace the STATE off-manifold via reverse-dynamics rollout (SRA / ROMI-style) FROM off-manifold open positions BACK toward the expert manifold, leaving the action-history channel byte-for-byte intact so g_recent's temporal damping is preserved; relabel the corrective action via the clean restore-to-manifold supervisor (the diffusion restore-to-clean route arXiv 2510.14467 is a legal alternative)."
  - **ARMS** (kkanbu, verbatim): "(1) OFF = v5_clean no-aug (78.72); (2) ON = history-preserving reverse-dynamics commit-to-manifold; (3) YES re-run B4 DART-ON (55.33) as a third contrast arm — I want it, because that's exactly what isolates 'operator' as the axis: same >1.5m volume, same sub-1.5m left raw, only the production method differs."
  - **SINGLE AXIS**: the SYNTHESIS OPERATOR (history-preserving reverse-dynamics commit-to-manifold) vs DART action-history-perturbation+relabel vs OFF.
  - **Held identical across arms** (kkanbu, verbatim): "synthesis VOLUME, the >1.5m band, sub-1.5m unsynthesized, the core MLP, training schedule, eval sweep." (Inherits the B4 OFF training recipe: LIDAR-Attention + k=3 velocity BC student, core MLP (512,256,128), env V5, δ=0.04 training, six-density eval, no value head, no shaping.)

- **Expected outcome** (kkanbu, verbatim): "ON lifts composite toward/above OFF's 78.72 and δ0.16 ≥ +5pp over OFF's 60% (≥65%), AND the novel open-space dither failure that DART introduced (48% timeout at δ0.01) does NOT appear — because the operator preserves yaw damping instead of stripping it."

- **Expected falsification** (kkanbu, verbatim): "Hypothesis that coverage is the lever and DART was merely the wrong delivery method is FALSIFIED if ON's δ0.16 success does not rise by ≥+5pp over OFF's 60% AND does not generalize below the 1.5m clearance floor — i.e., if a history-preserving operator fails the same way DART did, the disease was never coverage."

- **Mechanism gate** (kkanbu, verbatim — LOAD-BEARING): "a composite/δ0.16 lift COUNTS only if matched_state_gain_vs_manifold_distance.py shows g_recent stays near OFF's healthy high-damping value (≈0.50, NOT collapsed toward 0.07) and k_e stays near OFF's ≈0.08 (NOT inflated to 0.24); I read it as the matched-state regression of yaw response on action-history vs manifold-distance, exactly as it produced the B4 readings. If the number moves but the gains drift toward DART's broken signature, I reject it as the same intrinsic harm wearing a new coat."

- **Degeneracy guard** (kkanbu, verbatim — pre-registered, build-time): "pre-register a clean-relabel target of history→label correlation ≈ 0 on the synthesized rows, measured at BUILD time before any training — B4 hit 0.685 against an intended 0, so I will not assume the operator decorrelates 'for free'; if the synthesized rows' measured corr is not driven genuinely toward ~0 (say ≤0.1), the build is rejected and re-relabeled before a single training step."

- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence recorded in iteration_1.md). (1) LIDAR-only BC student, synthesis relabels a velocity action; (2) locomotion frozen, no joint-controller gradients; (3) offline augmentation from v5_clean, physics/room/obstacle-gen untouched; (4) standard six-density sweep, falsifier only reads per-density success; (5) derived FROM v5_clean with v5_clean UNMODIFIED and synthesis volume held at B4's >1.5m volume (no 10× scale-up); (6) core MLP (512,256,128) held identical across arms; (7) env = V5 across arms; (8) δ=0.04 fixed across training steps, sub-1.5m provably never synthesized (offline coverage, not a density schedule). No violation flagged, so no corrective iteration needed.

- **Anchor reference**: null (d09 is anchorless by construction — paradigm-discovery stream, §12.6; verbatim from kkanbu's response). Bar = the `expected_falsification` clause above, not a paradigm anchor. (Cross-stream champion d07-B1 armA = 87.28 noted only as a non-binding yardstick.)

- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — B1/B2/B3/B4 all `reopen_candidate: false`) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | synthesis-operator-swap / reverse-dynamics coverage | Swap DART action-history-perturbation for a history-preserving reverse-dynamics "commit-to-manifold" state-displacement + clean relabel over the >1.5m open band; 3 arms (OFF 78.72 / ON / DART-ON 55.33); lift counts only if g_recent/k_e stay near OFF (mechanism gate) and synth-row history→label corr ≤0.1 at build time (degeneracy guard); sub-1.5m unsynthesized = falsifier. | filled |
