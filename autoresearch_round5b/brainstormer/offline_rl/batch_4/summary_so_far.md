# Summary So Far — Brainstormer, Stream `offline_rl`, Batch 4

## 1. This stream-batch's websearch findings
(autoresearch_round5b/websearches/offline_rl/batch_4/report.md, iter 1-3)
- Under output-feature normalization (OFN) the value scale concentrates in the LAST (output) layer — Gogianu 2021 shows spectral/Lipschitz control matters most at the penultimate, which OFN already covers, so the surviving constraint target is the q_out/v_out head, not the body.
- CRITICAL CAUTION: a naive head ℓ2 / weight-norm / spectral clip on the head can itself produce the constant-Q collapse B3 hit (it strips the magnitude the critic uses to discriminate). Must use a magnitude-preserving variant.
- Best dual-purpose lever = PopArt (van Hasselt): ART normalizes the TD-target scale (kills the ~r̄/(1−γ)≈200 inflation traced to normalize_rewards=false); POP re-parameterizes the output affine head so raw outputs/ordering are preserved by construction → bounds scale WITHOUT degenerating advantage. Fallback: SimbaV2 (2025) hyperspherical head with a positive shift coordinate.
- Reward scaling alone is weak (PARS 2025) and helps IQL less (in-sample) — treat reward normalization as a co-lever, not standalone. Gate non-negotiable: constant Q→uniform AWR→BC is recognized (CRR, "the critic is critical"); keep B3's action-discrimination gate (Q std across actions > 0) BEFORE reading k=1.

## 2. Project conventions for this stream (program.md §12.3, §5 — verbatim)
- §12.3: "Available algorithms with trainers wired: IQL, CQL." Defaults: "IQL: expectile = 0.7, temperature = 3.0".
- §12.3: "Known constraint (R4 lesson…): expert-only demos limit what offline RL can learn beyond BC. Streams attempting offline RL should consider hybrid offline→online or data-augmentation variants if pure offline plateaus."
- §12.3 (core-MLP deviation): "The (512,256,128) core-MLP constraint (§5) remains non-negotiable for every batch-1+ autoresearch experiment; a batch-1+ offline_rl slot should bring the policy onto the standard core (the attention block may be treated as an auxiliary module around it)."
- §5 immutable: "Network hidden sizes (512,256,128) immutable; auxiliary modules around it are free." / "Training data scale: keep roughly the same order of magnitude of demonstrations (10k-scale, not 10× more)." / "Evaluation pipeline: the six-density sweep with the fixed composite weighting. Only the target density varies."

## 3. Within-stream prior cards (R5)
- offline_rl-B0 (anchor): IQL, [256,256,256]+attention critic/value, [256,256] actor, k=0, normalize_rewards=false. 3-seed re-anchor → composite 62.98 [CI 60.44–65.94] (state/anchors/offline_rl.json).
- offline_rl-B1 (complete): IQL critic diverged to NaN; falsified. ~anchor via a rescued pre-divergence checkpoint. reopen=false.
- offline_rl-B2 (complete): added k=1 + actor stabilizers — mis-targeted the already-most-protected ACTOR; critic still diverged; k=1 never fairly tested. reopen=false.
- offline_rl-B3 (complete): OFN (unit-sphere body norm) + critic grad-clip(1.0) + critic LR 1e-4, actor reverted to anchor, (512,256,128) core, k=1. PRIMARY gate FAILED — critic still diverged (|q_mean|max 216.5, head weight-norm tracks q_mean ~1:1, grows monotonically 64→216). Mechanism (3-turn): OFN bounds the body to the unit sphere but the unbounded q_out/v_out linear head absorbs the entire scale (|q|≈‖w_head‖). At the eval checkpoint V std across states = 0.000 (constant ≡67.7), Q≡V across all actions → advantage≈0 → AWR ≡ BC → composite 62.28 ≈ anchor (BC ceiling). reopen=false. Promoted tool: tools/iql_critic_head_scale_and_discrimination_probe.py.
- Stream's own anchor: state/anchors/offline_rl.json (62.98, non-provisional).

## 4. Cross-stream R5 cards relevant to this stream
None whose part 7 directly attacks this stream's constraint.

## 5. Reopen candidates in this stream
None — B1/B2/B3 all have reopen_candidate: false.

## 6. What is UNKNOWN
1. Can a magnitude-preserving head/target normalization (PopArt) bound the value scale at the head AND keep the critic discriminating (Q std across actions > 0), where OFN-only failed? (B3 part 6a: reward-norm alone enough, or is constant-collapse intrinsic to OFN+expert-only data?)
2. The existing convergence gate would PASS a bounded-but-constant critic. B4 must add the advantage-discrimination gate (B3 part 7 rung 4) so a "converged but flat" critic FAILS before any k=1 claim.
3. Pre-registered (§12.3): even a discriminating critic may not clear anchor CI upper 65.94 on the OOD tail (data-coverage driven). If so, route NEXT batch to slice-only / hybrid offline→online augmentation, not more critic surgery.
