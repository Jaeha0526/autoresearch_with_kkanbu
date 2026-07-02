# Websearch Report — Stream `d09`, Batch 4

**Stream**: d09 (new / paradigm-discovery — safety mechanisms vs the δ0.16 OOD tail; anchorless)
**Batch**: 4
**Total iterations**: 2 (kkanbu declared ENOUGH on Turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (1 corrupted PDF — DADAgger; recovered from search snippet/abstract)
**Cap hit**: no (closed at iteration 2 of 5)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- "DART noise-injected behavior cloning covariate shift off-distribution coverage"
- "DAgger privileged teacher relabeling out-of-distribution states quadruped navigation"
- "control barrier function safety filter inference-time projection layer learned policy"

**Search resolution**:
- DART term → [see iteration_1.md](iteration_1.md)
  - Key finding: DART synthesizes off-manifold coverage by injecting OPTIMIZED noise (matched to the trained policy's error) into the supervisor's actions during demo collection — offline, no online rollouts, no relabeling; directly produces a derived/augmented dataset that respects no-curriculum + fixed-δ. [cite: https://bair.berkeley.edu/blog/2017/10/26/dart/ ; http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf]
- DAgger/teacher term → [see iteration_1.md](iteration_1.md)
  - Key finding: DADAgger queries the expert ONLY for OOD states detected via ensemble action-variance — anchors exactly the near-empty / >3m-clearance region d09 fails on. [cite: https://arxiv.org/pdf/2301.01348]
- CBF term → [see iteration_1.md](iteration_1.md)
  - Key finding: inference-time CBF/latent-barrier filters exist for the held B5 fallback, BUT learned filters with fixed thresholds are unreliable "in regions poorly represented during training" — the filter inherits the same OOD-coverage hole, so coverage is the root lever, not the filter. [cite: https://arxiv.org/abs/2511.18606 ; https://arxiv.org/pdf/2003.08028]

### Turn 2 — ENOUGH
**kkanbu declared ENOUGH** (verbatim in [iteration_2.md](iteration_2.md)). Rationale: the field
context resolves the only load-bearing question — coverage (not the safety filter) is the root
lever, and BOTH legal coverage routes (DART-style offline noise-synthesis; privileged-expert
offline relabel of synthesized near-empty states) fit the hard constraints as derived datasets.
kkanbu added a sharp design demand (see "For the brainstormer"). No further search run after the
ENOUGH token.

## Citations summary
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf (blog: https://bair.berkeley.edu/blog/2017/10/26/dart/) — used in: iteration_1 (Term 1) [PRIMARY coverage-synthesis precedent]
- [Wang & Losey 2025] "Stable-BC: Controlling Covariate Shift With Stable Behavior Cloning" — https://www.researchgate.net/publication/387784113_Stable-BC_Controlling_Covariate_Shift_With_Stable_Behavior_Cloning — used in: iteration_1 (Term 1)
- [2025] "Latent Policy Barrier: Learning Robust Visuomotor Policies by Staying In-Distribution" (arXiv 2508.05941) — https://arxiv.org/pdf/2508.05941 — used in: iteration_1 (Terms 1 & 3) [inference-time stay-in-distribution; B5-relevant]
- [Tang et al. 2023] "DADAgger: Disagreement-Augmented Dataset Aggregation" (arXiv 2301.01348) — https://arxiv.org/pdf/2301.01348 — used in: iteration_1 (Term 2) [PRIMARY OOD-targeted relabeling precedent]
- [2025] "TAR: Teacher-Aligned Representations via Contrastive Learning for Quadrupedal Locomotion" (arXiv 2503.20839) — https://arxiv.org/pdf/2503.20839 — used in: iteration_1 (Term 2) [representation-anchoring; distinctness flag vs d08]
- [2024] "When Should We Prefer State-to-Visual DAgger Over Visual RL?" (arXiv 2412.13662) — https://arxiv.org/html/2412.13662v1 — used in: iteration_1 (Term 2)
- [2025] "How to Train Your Latent Control Barrier Function" (arXiv 2511.18606) — https://arxiv.org/abs/2511.18606 — used in: iteration_1 (Term 3) [B5 fallback]
- [2020] "A Control Barrier Perspective on Episodic Learning via Projection-to-State Safety" (arXiv 2003.08028) — https://arxiv.org/pdf/2003.08028 — used in: iteration_1 (Term 3) [B5 fallback]
- [2024] "Practical Considerations for Discrete-Time Implementations of CT-CBF Safety Filters" (arXiv 2404.12329) — https://arxiv.org/pdf/2404.12329 — used in: iteration_1 (Term 3) [B5 deployment caveat]

## Dead ends
- DADAgger PDF (2301.01348) fetch returned corrupted binary; mechanism recovered from the WebSearch snippet + abstract (ensemble action-variance OOD detection + selective expert query). Not a content dead end, just a fetch failure — flagged for honesty.
- Online-DAgger-at-OOD-density route → partial dead end under the hard constraints: the env trains only at δ=0.04 with no curriculum, so the policy cannot be rolled out at OOD densities to query a teacher online. The legal residue is OFFLINE state-synthesis (place near-empty/>3m-clearance states offline) labeled by the v5_clean-generating privileged expert — a derived dataset.

## For the brainstormer
- **Committed direction (kkanbu, this batch): attack OOD COVERAGE, not the safety objective.** B3 closed in-training value-gradient shaping (any λ) as structurally unsafe; B4 should re-establish the OFF baseline (no value head, no shaping) PLUS augment demo coverage of the near-empty / >3m-clearance regime via a DERIVED dataset. Reference d09 OFF baseline composite ≈ 77.6, ~69% @ δ=0.16.
- **Two legal, constraint-respecting coverage routes to choose between:** (1) **DART-style optimized-noise demo synthesis** (Laskey 2017) — inject error-matched noise into the v5_clean supervisor's actions to manufacture off-manifold recovery states; fully offline, no curriculum, derived dataset. (2) **DADAgger-style OOD-targeted relabeling** (2301.01348) — use ensemble action-variance to find off-manifold/near-empty states and have the privileged expert (the one that generated v5_clean) relabel ONLY those; offline state-synthesis since online OOD-density rollout is barred.
- **kkanbu's NON-NEGOTIABLE design demand (load-bearing):** beating the >3m-clearance OOD tail is NOT sufficient evidence. B4 MUST include (a) an ablation that holds synthesized-coverage FIXED while toggling whatever induces the invariant circuit, and (b) a mechanistic probe of coverage-induced-invariance vs union-memorization. **Sharp falsifier (kkanbu's words):** "invariance is dead if performance tracks the synthesized support boundary rather than holding across an UNSYNTHESIZED density band." Design an eval that tests a density band the synthesis did NOT explicitly cover.
- **B5 fallback (hold, do not design now): eval-time / inference-time CBF or latent-policy-barrier filter** (2511.18606, 2508.05941, 2003.08028) — no training shaping, sidesteps B3's weight-level gain pathology. CAVEAT to carry: learned safety filters with fixed thresholds degrade in poorly-covered regions, so a B5 filter inherits the same OOD-coverage hole — another reason coverage is the prior lever.
- **Distinctness guard:** TAR-style contrastive teacher-aligned REPRESENTATION (2503.20839) drifts into d08's density-invariance-via-encoder territory. Keep d09-B4 framed as DATA-COVERAGE anchoring of the BC trunk (control behavior), not as a new encoder/representation objective.
- **Hard constraints to honor in the slot:** LIDAR-only student; frozen locomotion; core MLP (512,256,128) immutable; V5 env; train only at δ=0.04; do NOT modify canonical v5_clean (derived/augmented dataset OK); no curriculum.
