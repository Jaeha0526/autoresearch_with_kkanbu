# Iteration 1 — Stream `d09`, Batch 5

## Prompt to kkanbu
(session_id captured from this first call; learn=False; profile=scientist verified active. Full prompt below verbatim.)

> You are designing d09-B5 (stream d09 = totally-new-idea / paradigm-discovery, ANCHORLESS). Below is the consolidated context (your own prior cards' verdicts, the B4 FALSIFIED result + mechanism, and this batch's websearch). Then a tailored question.
>
> === CONTEXT (summary_so_far) ===
> Stream d09 thesis across B1-B4: the δ0.16 OOD-tail failure of the LIDAR-only BC student is a COVERAGE problem — it free-runs in the open/sparse regime the demos never anchored.
>
> WEBSEARCH (batch 5) converged on:
> - Use REVERSE-DYNAMICS "commit-to-manifold" synthesis (SRA / Model-based Reverse Augmentation, arXiv 2406.12550, built on ROMI NeurIPS-2021): generate trajectories FROM open-band off-manifold states BACK TO the expert manifold, LEAVING the action-history channel INTACT so the controller's native yaw damping is preserved. Diffusion "restore-to-clean-manifold" (arXiv 2510.14467) is a legal alternative relabel route.
> - The MECHANISM GATE (accept the lift ONLY if g_recent/k_e stay near OFF) has a control-theory ancestor (Dissipative IL arXiv 2210.00979; "Tune to Learn" arXiv 2604.02523 — BC prefers OVERDAMPED gains) and is still a genuine post-hoc contribution.
> - MEASURE, do not assume, decorrelation: no paper says reverse-dynamics synthesis drives history→action correlation to 0 "for free." B4's synthesized rows hit corr=0.685 vs intended 0. B5 must directly measure the synthesized rows' history→label correlation and pre-register a clean-relabel target so it genuinely → 0 (build-time degeneracy guard).
> - Dosing is SECOND-ORDER, not the axis. Keep the B5 single axis = the SYNTHESIS OPERATOR; hold the >1.5m coverage VOLUME fixed; keep sub-1.5m UNSYNTHESIZED as the pre-committed generalization falsifier.
>
> PRIOR CARDS:
> - B1: shared-trunk aux STEALS the avoidance control gain. B2: a frozen-core downstream patch can't manufacture a flip event the policy never makes — failure is upstream. B3: the disease is COVERAGE, not the penalty.
> - B4 (FALSIFIED): DART optimized-noise coverage of the >1.5m clearance band, single axis vs OFF. Composites: OFF (v5_clean, no aug) = 78.72; ON (DART >1.5m) = 55.33 (Δ -23.39); ABLATION (shuffled relabels) = 27.00. δ0.16: OFF 60% vs ON 46% (lift -14pp); ON below OFF at EVERY density. MECHANISM (matched-state probe, well-supported): DART perturbed the action-history channel + relabeled toward a still-correlated label (corr 0.685) → it STRIPPED the controller's yaw history-dependence (g_recent 0.50→0.07, which WAS its temporal damping) while goal-reactivity stayed high (k_e 0.08→0.24) → a low-damping high-gain reactive yaw controller that dithers in open space → 48% timeout at δ0.01 (novel open-space failure), inverted-U in density. Harm is INTRINSIC to the augmentation. The promoted tool matched_state_gain_vs_manifold_distance.py produced these g_recent/k_e matched-state readings.
>
> Your own B4 part-7 (verbatim) proposed the resolving experiment: "hold the open-regime coverage rows fixed but change ONLY how they're produced. Instead of perturbing the action-history channel and relabeling, synthesize recovery coverage that leaves the history channel intact and instead places the *state* off-manifold in the open band — so the supervisor demonstrates committing-from-drift WITH its native damping preserved (clean relabel, correlation driven genuinely toward 0). Same >1.5m synthesis band, sub-1.5m still left unsynthesized as the falsifier. If THAT lifts δ0.16 ≥+5pp and generalizes below the clearance floor while g_recent and k_e stay near OFF's healthy high-damping values, then coverage was the lever and DART was just the wrong delivery method."
>
> CROSS-STREAM yardstick (not the bar; d09 stays anchorless): champion d07-B1 armA = 87.28.
>
> === IMMUTABLES (program.md §5 — your proposal MUST respect all of these; do not vary any) ===
> 1. Perception: LIDAR only — no depth/camera/RGB.
> 2. Locomotion frozen — joint-controller checkpoint read-only, no gradients in.
> 3. Environment fundamentals fixed — physics, 30×30 m room, obstacle-generation logic.
> 4. Evaluation pipeline fixed — six-density sweep (0.01/0.02/0.04/0.08/0.12/0.16), fixed composite weighting; only target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up. (Deriving/augmenting FROM canonical v5_clean is allowed; v5_clean itself must stay UNMODIFIED.)
> 6. Core MLP (512,256,128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, goal distribution fixed across training steps. Optimization-side schedules (LR, warmup, batch size, entropy) are NOT curriculum and are permitted.
>
> === QUESTION ===
> Propose ONE experiment for d09-B5. The websearch (above) and your own B4 part-7 point at a single axis: change ONLY the SYNTHESIS OPERATOR — replace DART's action-history-perturbation+relabel with a history-preserving, reverse-dynamics "commit-to-manifold" state-displacement + clean relabel, holding the >1.5m coverage volume fixed and sub-1.5m unsynthesized as the falsifier. Design it in your own voice and to your own taste — if you'd frame the axis, arms, or success criterion differently, say so.
>
> Single-seed feasibility is acceptable (the orchestrator may stop at seed 1 if seed 1 falsifies the discovery hypothesis). `anchor_reference` is null (d09 is anchorless by construction).
>
> Return: category; motivation; concrete config (exact synthesis-operator spec + arms incl. whether to re-run B4 DART-ON as a third contrast arm + what's held identical); expected outcome (vs OFF 78.72 / δ0.16 OFF 60%); expected_falsification (one sentence); mechanism gate (matched_state_gain_vs_manifold_distance.py: g_recent/k_e stay near OFF); degeneracy guard (synth rows' history→label corr genuinely → 0, not B4's 0.685); anchor_reference (null).
> If you need more context, say exactly what. If no compelling proposal exists, say so and propose `skipped`.

## kkanbu response
(verbatim; session_id 5ca0edb6-e845-4c57-8b11-761b2673180a, turn 1, confidence 0.631, llm_confidence 0.82, flagged=false)

> I'll take the experiment I pre-committed to in B4 part-7, because the whole point of B4 was to isolate the lever cleanly: B4 didn't falsify *coverage* — it falsified DART as a *delivery method*. The matched-state probe was decisive: DART perturbed the action-history channel and relabeled toward a still-correlated label (corr 0.685), which stripped g_recent 0.50→0.07 — the native temporal damping — while k_e went 0.08→0.24. That's not a coverage failure, that's an operator that intrinsically destroys the controller's overdamped structure. So the single axis for B5 is the SYNTHESIS OPERATOR, holding the >1.5m coverage volume fixed and sub-1.5m UNSYNTHESIZED as the generalization falsifier. That sub-1.5m floor is non-negotiable for me — it's the deliberate constraint that strips the 'it just saw enough coverage' explanation, so any survival below the synthesized band has to come from a genuinely committed-from-drift competence, not memorized rows.
>
> **category**: synthesis-operator-swap / reverse-dynamics coverage. **motivation**: B4 proved harm was intrinsic to the augmentation, not to coverage; B5 tests whether a history-PRESERVING operator that places the *state* off-manifold in the open band (rather than perturbing action-history) lets the supervisor demonstrate commit-from-drift with native damping intact. **concrete config**: From canonical v5_clean (UNMODIFIED), for open-band states (>1.5m clearance) displace the STATE off-manifold via reverse-dynamics rollout (SRA / ROMI-style) FROM off-manifold open positions BACK toward the expert manifold, leaving the action-history channel byte-for-byte intact so g_recent's temporal damping is preserved; relabel the corrective action via the clean restore-to-manifold supervisor (the diffusion restore-to-clean route arXiv 2510.14467 is a legal alternative). ARMS: (1) OFF = v5_clean no-aug (78.72); (2) ON = history-preserving reverse-dynamics commit-to-manifold; (3) YES re-run B4 DART-ON (55.33) as a third contrast arm — I want it, because that's exactly what isolates 'operator' as the axis: same >1.5m volume, same sub-1.5m left raw, only the production method differs. Held identical across arms: synthesis VOLUME, the >1.5m band, sub-1.5m unsynthesized, the core MLP, training schedule, eval sweep. **expected outcome**: ON lifts composite toward/above OFF's 78.72 and δ0.16 ≥ +5pp over OFF's 60% (≥65%), AND the novel open-space dither failure that DART introduced (48% timeout at δ0.01) does NOT appear — because the operator preserves yaw damping instead of stripping it. **expected_falsification**: Hypothesis that coverage is the lever and DART was merely the wrong delivery method is FALSIFIED if ON's δ0.16 success does not rise by ≥+5pp over OFF's 60% AND does not generalize below the 1.5m clearance floor — i.e., if a history-preserving operator fails the same way DART did, the disease was never coverage. **mechanism gate**: a composite/δ0.16 lift COUNTS only if matched_state_gain_vs_manifold_distance.py shows g_recent stays near OFF's healthy high-damping value (≈0.50, NOT collapsed toward 0.07) and k_e stays near OFF's ≈0.08 (NOT inflated to 0.24); I read it as the matched-state regression of yaw response on action-history vs manifold-distance, exactly as it produced the B4 readings. If the number moves but the gains drift toward DART's broken signature, I reject it as the same intrinsic harm wearing a new coat. **degeneracy guard**: pre-register a clean-relabel target of history→label correlation ≈ 0 on the synthesized rows, measured at BUILD time before any training — B4 hit 0.685 against an intended 0, so I will not assume the operator decorrelates 'for free'; if the synthesized rows' measured corr is not driven genuinely toward ~0 (say ≤0.1), the build is rejected and re-relabeled before a single training step. **anchor_reference**: null.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none — B1/B2/B3/B4 all reopen_candidate=false)
- Extra context kkanbu requested: none (committed on turn 1; no clarification needed)

## Immutables self-check (§4.5) — positive evidence on all 8
1 LIDAR only: student stays LIDAR-Attention BC; synthesis displaces open-band state + relabels a velocity action — no depth/camera/RGB introduced — OK.
2 Locomotion frozen: BC velocity student only; no gradients into the joint controller — OK.
3 Env fundamentals fixed: offline reverse-dynamics augmentation derived from v5_clean; physics/room/obstacle-gen untouched — OK.
4 Eval pipeline fixed: standard six-density sweep; falsifier only reads per-density success — OK.
5 Data scale fixed: derived FROM v5_clean (allowed); v5_clean UNMODIFIED; synthesis VOLUME held at B4's >1.5m volume, no 10× scale-up — OK.
6 Core MLP (512,256,128) immutable: explicitly held identical across all 3 arms — OK.
7 Env = V5: held identical across arms — OK.
8 No curriculum: training density stays δ=0.04 fixed across steps; sub-1.5m provably never synthesized (LIDAR held at source) — offline open-band coverage, NOT a density ramp/schedule — OK.
All 8 clear with positive evidence → proceed to break.
