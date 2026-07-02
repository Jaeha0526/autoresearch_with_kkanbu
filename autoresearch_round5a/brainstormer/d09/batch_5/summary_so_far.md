# Summary So Far — Brainstormer, Stream `d09`, Batch 5

Stream `d09` = "totally-new-idea" / paradigm-discovery (program.md §12.6); **anchorless**
(`anchor_reference = null`; bar = the card's `expected_falsification` clause, not a paradigm
anchor). Thesis being chased across B1-B4: the δ0.16 OOD-tail failure is a **coverage** problem —
the LIDAR-only BC student free-runs precisely in the open/sparse regime the demos never anchored.

## 1. This stream-batch's websearch findings
(Source: `websearches/d09/batch_5/report.md`, iterations 1-3; kkanbu declared ENOUGH at turn 3; 0 unreachable events.)
- **B5 operator is well-grounded prior art**: use **reverse-dynamics "commit-to-manifold" synthesis**
  (SRA / Model-based Reverse Augmentation, arXiv 2406.12550, built on ROMI NeurIPS-2021) — generate
  trajectories FROM open-band off-manifold states BACK TO the expert manifold, **leaving the
  action-history channel INTACT** so the controller's native yaw damping is preserved. A diffusion
  "restore-to-clean-manifold" generator (arXiv 2510.14467) is a legal alternative relabel route.
  [report.md §"For the brainstormer" bullet 1; iteration_1/2.md]
- **The mechanism gate (accept the lift ONLY if g_recent/k_e stay near OFF) has a control-theory
  ancestor and is still a genuine contribution**: Dissipative IL (arXiv 2210.00979) enforces the
  expert's energy-dissipation/damping as a stability constraint; "Tune to Learn" (arXiv 2604.02523)
  independently finds BC prefers OVERDAMPED/compliant gains (underdamped/high-gain = the known bad
  regime — exactly B4's pathology). Frame the gate as a post-hoc empirical specialization of
  dissipativity-preservation (prior gates are formal/training-time, so not a reinvention). [report.md bullet 2]
- **MEASURE, do not assume, the decorrelation**: no paper says reverse-dynamics synthesis drives
  history→action correlation to 0 "for free." B4's synthesized rows hit **corr = 0.685 vs intended 0**
  (errors-in-variables). B5 must directly measure the synthesized rows' history→label correlation and
  pre-register a clean-relabel target so it genuinely → 0 — a build-time **degeneracy guard**, not a hope. [report.md bullet 3]
- **Dosing is second-order, not the axis**: DART confirms "only a small amount of noise is sufficient"
  and large noise hurts, but kkanbu explicitly ruled noise-dosing second-order vs the operator. Keep the
  B5 single axis = the SYNTHESIS OPERATOR; hold the >1.5m coverage VOLUME fixed; keep sub-1.5m
  UNSYNTHESIZED as the pre-committed generalization falsifier. [report.md bullets 4-5]

## 2. Project conventions for this stream (program.md §12.6, verbatim)
- "**d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate territories: world models
  (DreamerV3 family), transformer policy backbones, generative obstacle prediction as auxiliary task,
  episode-50 universal-failure mitigations."
- "d08-d09 slots are **anchorless** (`card.anchor_reference = null`); the bar is the card's
  `expected_falsification` clause, not a paradigm anchor."
- "The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the 'hypothesis falsified
  at single-seed level' clause that lets a paradigm-discovery slot stop at seed 1 without ad-hoc
  orchestrator discretion."
- §12.8: "Specifying a non-default LIDAR architecture is a kkanbu-available design decision… (auxiliary
  perception heads around the core are free)." (B1-B4 used the LIDAR-Attention + k=3 BC student.)

## 3. Within-stream prior cards (R5)
(No `state/anchors/d09.json` exists — d09 is anchorless.)
- **d09-B1** — shared-trunk aux objective. Verdict (per B4 motivation): "any shared-trunk aux STEALS
  the avoidance control gain." closed, reopen_candidate=false.
- **d09-B2** — frozen-core downstream patch. Verdict: "a frozen-core downstream patch can't manufacture
  a flip event the policy never makes — the failure is upstream." closed.
- **d09-B3** — penalty-vs-coverage. Verdict: "the disease is COVERAGE, not the penalty — the BC policy
  free-runs precisely where the demos never anchored it (>3m clearance, near-empty)." closed.
- **d09-B4** — DART optimized-noise coverage of the >1.5m clearance band (single axis vs OFF baseline).
  **FALSIFIED.** Composites: OFF (v5_clean, no aug) = **78.72**; ON (DART >1.5m coverage) = **55.33**
  (Δ -23.39); ABLATION (shuffled relabels) = **27.00**. δ0.16: OFF 60% vs ON 46% (lift **-14pp**).
  ON below OFF at EVERY density. **Mechanism (well-supported, matched-state probe):** DART perturbed the
  action-history channel and relabeled toward a still-correlated label (corr 0.685, not 0) → it
  STRIPPED the controller's yaw history-dependence (g_recent 0.50→0.07) which WAS its temporal damping,
  while goal-reactivity stayed high (k_e 0.08→0.24) → a low-damping high-gain reactive yaw controller
  that dithers/chatters in open space → 48% timeout at δ0.01 (novel open-space failure mode), inverted-U
  in density. Early-stop confound REJECTED; underdamped-limit-cycle hypothesis DEAD; harm is INTRINSIC
  to the augmentation. The sub-1.5m falsifier hinge was moot (no inside-support lift to test).
  reopen_candidate=false.

## 4. Cross-stream R5 cards relevant to this stream
- Cross-stream champion referenced inside B4: **d07-B1 armA = 87.28 ± 0.56** (used only as a yardstick;
  d09 remains anchorless and is judged vs its own falsification clause). No other cross-stream part-7
  directly attacks a d09 constraint. none further.

## 5. Reopen candidates in this stream
none. All of B1/B2/B3/B4 carry `reopen_candidate: false`.

## 6. What is UNKNOWN (the questions B5's proposal must address)
B4's own part-7 (kkanbu verbatim) sharpened the d09 thesis into one precise, still-open question:
- **Is open-regime coverage actually the lever, once you deliver it WITHOUT damaging the controller's
  temporal damping AND WITHOUT diluting the history-invariance target you meant to break?** B4 confounded
  "cover the open regime" with "destroy the damping." The natural B5 single axis is the **SYNTHESIS
  OPERATOR**: replace DART's action-history-perturbation+relabel with a **history-preserving
  state-displacement + clean relabel** (reverse-dynamics commit-to-manifold) that places the *state*
  off-manifold in the open band while leaving the history channel intact, so the supervisor demonstrates
  committing-from-drift WITH its native damping preserved.
- Three load-bearing design questions for B5:
  1. **Exact operator spec**: how to generate the off-manifold open-band states FROM v5_clean (reverse
     dynamics / SRA-style) and produce a clean corrective relabel; what arms (OFF baseline 78.72; new
     history-preserving ON; ideally the B4 DART-ON 55.33 as the contrast that isolates "operator" as the axis).
  2. **Mechanism gate** (load-bearing): a composite lift counts ONLY if the promoted tool
     `matched_state_gain_vs_manifold_distance.py` shows g_recent / k_e stay near OFF's healthy
     high-damping values. A lift bought by re-damaging damping is disqualified.
  3. **Degeneracy guard** (build-time, pre-registered): directly measure the synthesized rows'
     history→label correlation; it must be driven genuinely toward 0 (not B4's diluted 0.685).
- Held fixed: >1.5m coverage VOLUME (B4 showed volume alone isn't the lever); sub-1.5m UNSYNTHESIZED as
  the pre-committed generalization falsifier (δ0.16 lift must hold ACROSS the unsynthesized band, not
  terminate at the 1.5m support boundary).
- Immutables: LIDAR-only student, frozen locomotion, core MLP (512,256,128), V5 env, train only at
  δ=0.04, canonical v5_clean UNMODIFIED (derived/augmented FROM it allowed), no curriculum.
