# Websearch Report — Stream `d09`, Batch 5

**Stream**: d09 (new / paradigm-discovery — anchorless; safety/coverage vs the δ0.16 OOD tail)
**Batch**: 5
**Total iterations**: 3 (kkanbu declared ENOUGH on Turn 3)
**Total WebSearch calls**: 5
**Total WebFetch calls**: 6 (2 PDF size-overflows + 1 binary-corrupt recovered via the arXiv abstract page)
**Cap hit**: no (closed at iteration 3 of 5)
**kkanbu unreachable events**: 0 (profile=scientist verified active before first call; session c5a6ce4d reused across all 3 turns; learn=False on every call)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (chase the OPERATOR, not more coverage — B4 held coverage volume fixed and the operator alone flipped 78.7→55.3):
- "counterfactual data augmentation imitation learning state perturbation off-manifold relabel"
- "DAgger noise injection destabilizing temporal smoothing recurrent policy behavior cloning"
- "behavior-constrained data augmentation preserve learned controller invariant offline navigation"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: SRA (Model-based REVERSE Augmentation) builds a reverse-dynamics model generating trajectories FROM expert-unobserved states TOWARD expert-observed states — the direct prior art for the B5 history-preserving state-displacement + committing-back-to-manifold operator. [cite: https://arxiv.org/abs/2406.12550]
  - Also: Variational Counterfactual Reasoning (identifiable VAE, clean generative counterfactual). [cite: https://arxiv.org/pdf/2310.04706]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: DART confirms DAgger noise can HURT vs plain BC and "only a SMALL amount of noise is sufficient" (supports B4's σ-too-large diagnosis); NO paper on noise-relabel stripping a recurrent/temporal-damping structure → B4's damping-strip mechanism looks novel. [cite: http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: GuDA constrains augmentation at GENERATION time (dynamics-invariant, task-progress) but has NO post-hoc per-augmentation gate — so the B5 g_recent/k_e mechanism gate is a genuine addition. [cite: https://arxiv.org/html/2310.18247v3]

### Turn 2
**kkanbu asked for** (sub-question (b) is load-bearing: verify the damping-gate novelty before claiming it; (a) does reverse-dynamics decorrelate for free):
- "learned controller frequency response / low-pass behavior cloning closed-loop stability augmentation acceptance"
- "reverse dynamics model implicit feature decorrelation off-manifold recovery imitation"
(kkanbu deliberately dropped the small-vs-large noise dosing question as second-order.)

**Search resolution**:
- Term 1 → [see iteration_2.md](iteration_2.md)
  - Key finding: Dissipative Imitation Learning enforces QSR-dissipativity/passivity (the expert's damping property) as a convex TRAINING-TIME constraint and recovers closed-loop stability — the control-theory ancestor of the B5 mechanism gate (but formal/training-time, not a post-hoc empirical gain gate). [cite: https://arxiv.org/pdf/2210.00979]
  - "Tune to Learn" independently finds BC benefits from COMPLIANT/OVERDAMPED gains (underdamped/high-gain is the known bad regime) — corroborates the B4 mechanism. [cite: https://arxiv.org/abs/2604.02523]
- Term 2 → [see iteration_2.md](iteration_2.md)
  - Key finding: ROMI (reverse model-based imagination) is the established backbone SRA builds on (reverse-dynamics committing-to-manifold is NOT novel → B5 operator is well-grounded); diffusion-restore-to-clean-manifold is an alternative clean-relabel generator. NO paper answers whether reverse-dynamics decorrelates history→action implicitly → empirical question for B5. [cite: https://proceedings.neurips.cc/paper/2021/file/f5e647292cc4e1064968ca62bebe7e47-Paper.pdf ; https://arxiv.org/html/2510.14467v1]

### Turn 3 — ENOUGH
**kkanbu declared ENOUGH** (verbatim in [iteration_3.md](iteration_3.md)). Rationale: both sub-questions
have resolved from literature gaps into EMPIRICAL questions B5 must measure directly; the operator is
grounded (ROMI/SRA + diffusion-restore), the mechanism gate has its ancestry (Dissipative IL + "Tune to
Learn"), and whether reverse-dynamics decorrelates history→action "for free" has no paper to settle it —
so it must be MEASURED in B5, not read out of the literature. No search run after the ENOUGH token.

## Citations summary
- [Xu et al. 2024] "Offline Imitation Learning with Model-based Reverse Augmentation" (SRA) — https://arxiv.org/abs/2406.12550 — used in: iteration_1 (Term 1), iteration_2 (Term 2). PRIMARY B5-operator prior art.
- [Zhang et al. 2023] "Offline Imitation Learning with Variational Counterfactual Reasoning" — https://arxiv.org/pdf/2310.04706 — used in: iteration_1 (Term 1). Clean generative counterfactual.
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf — used in: iteration_1 (Term 2). Confirms small-noise-only / noise-can-hurt premise.
- [Corrado et al. 2023] "Guided Data Augmentation (GuDA)" — https://arxiv.org/html/2310.18247v3 — used in: iteration_1 (Term 3). Constrained-at-generation, no post-hoc gate.
- [Yin et al. 2022] "Dissipative Imitation Learning for Robust Dynamic Output Feedback" — https://arxiv.org/pdf/2210.00979 (sparse-data variant https://arxiv.org/pdf/2309.06658) — used in: iteration_2 (Term 1). Control-theory ancestor of the damping/dissipativity gate.
- [2026] "Tune to Learn: How Controller Gains Shape Robot Policy Learning" — https://arxiv.org/abs/2604.02523 — used in: iteration_2 (Term 1). BC prefers overdamped/compliant gains.
- [Wang et al. 2021] "Offline RL with Reverse Model-based Imagination (ROMI)" — https://proceedings.neurips.cc/paper/2021/file/f5e647292cc4e1064968ca62bebe7e47-Paper.pdf — used in: iteration_2 (Term 2). Reverse-dynamics backbone of SRA.
- [2025] "Restoring Noisy Demonstration for Imitation Learning with Diffusion Models" — https://arxiv.org/html/2510.14467v1 — used in: iteration_2 (Term 2). Diffusion drift→clean-manifold restore.

## Dead ends
- "noise-relabel STRIPS the controller's temporal damping / low-pass" (Term 2, turn 1): no paper found that studies this specific recurrent-destabilization mechanism. Not a search failure — appears to be a genuine novelty of the d09-B4 finding. Flagged so the brainstormer can claim novelty honestly.
- "does reverse-dynamics synthesis IMPLICITLY decorrelate the action-history channel from the label" (Term 2, turn 2): no paper answers it. Resolved by kkanbu as an EMPIRICAL question for B5 (measure history→label correlation of synthesized rows), not a literature gap.
- WebFetch PDF overflows: 2406.12550 and 2604.02523 PDFs exceeded maxContentLength; 2310.04706 PDF returned corrupt binary. All three recovered via their arXiv abstract pages (/abs/). No content lost.

## For the brainstormer
- **B5 operator is well-grounded prior art — use reverse-dynamics committing-to-manifold, NOT action-history perturbation.** SRA (2406.12550, built on ROMI NeurIPS-2021) generates trajectories FROM expert-unobserved (open-band) states BACK TO the expert manifold. This IS the "history-preserving state-displacement + supervisor demonstrates committing-from-drift" operator B4's part-7 proposed; the action-history channel stays intact, so the controller's native yaw damping is preserved. A diffusion-based "restore-to-clean-manifold" generator (2510.14467) is a legal alternative relabel route.
- **The mechanism gate (accept the coverage lift ONLY if g_recent/k_e stay near no-aug OFF) has a control-theory ancestor and is still a genuine contribution.** Dissipative IL (2210.00979) enforces the expert's energy-dissipation/damping property as a stability constraint; "Tune to Learn" (2604.02523) independently confirms BC prefers OVERDAMPED/compliant controllers (underdamped/high-gain is the known bad regime — exactly B4's pathology). Frame the gate as an EMPIRICAL post-hoc specialization of dissipativity-preservation (prior gates are formal/training-time, so this is not a reinvention).
- **MEASURE, do not assume, the decorrelation.** No paper says whether reverse-dynamics synthesis drives history→action correlation to 0 "for free." B5 must directly measure the history→label correlation of the synthesized rows (B4 hit 0.685 vs intended 0). Pre-register the clean-relabel target so this correlation genuinely → 0, and report it as a build-time degeneracy guard, not a hope.
- **Dosing is second-order, not the axis.** DART confirms "only a small amount of noise is sufficient" and large noise hurts — but kkanbu explicitly ruled noise-dosing a second-order lever vs the operator. Keep the B5 single axis = the SYNTHESIS OPERATOR (history-preserving state-displacement + clean relabel) vs the OFF baseline, holding the >1.5m coverage volume and the sub-1.5m-unsynthesized falsifier fixed.
- **Constrained-at-generation ≠ gated.** GuDA (2310.18247) enforces augmentation quality at GENERATION time via dynamics-invariant transforms but does NOT post-hoc gate — reinforcing that the B5 post-hoc damping/gain gate is the load-bearing novelty. Keep both: dynamics-consistent synthesis AND the post-hoc g_recent/k_e acceptance gate.
- **Honor the hard constraints:** LIDAR-only student, frozen locomotion, core MLP (512,256,128) immutable, V5 env, train only at δ=0.04, do NOT modify canonical v5_clean (derived dataset only), no curriculum. Keep sub-1.5m clearance UNSYNTHESIZED as the pre-committed generalization falsifier (δ0.16 lift must hold ACROSS the unsynthesized band, not terminate at the 1.5m support boundary).
