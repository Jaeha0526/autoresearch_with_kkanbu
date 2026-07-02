# Summary So Far — Brainstormer, Stream `d11`, Batch 4

Stream class: **tuning within constraint** (§12.7). d11 re-targets the current
cross-stream champion. Champion at brainstorm time (index.md): **d07-B1 = 87.28 ± 0.56,
CI [86.89, 88.00]** (3-seed, complete). d07-B3 tau_1.5=93.28 is **single-seed only, NOT
promoted** → not the bar (index.md L256). So the anchor_reference for d11-B4 is `d07-B1`.

## 1. This stream-batch's websearch findings
Source: `websearches/d11/batch_4/report.md` (+ iteration_1.md, iteration_2.md). The B4 idea
(kkanbu's own d11-B3 part-7 "resolving experiment") = hold the strongest deployed policy
FULLY FIXED and bolt on an inference-only clearance-conditioned forward-speed cap. The
search grounded three field-recognized primitives:
- **(1) Post-hoc CBF/safety-filter on a frozen nominal policy** — runtime CBF-QP that
  minimally modifies an arbitrary FIXED policy's action, no retraining; the field NAMES it a
  distinct runtime component ("safety filter"/"shield"), not a policy hyperparameter
  [arXiv 2410.11157, WebFetch-verified].
- **(2) Clearance-conditioned monotone velocity scaling + collision-cone approach-gating** —
  "progressively scales base velocity as the robot approaches"; fire only when the closing
  vector enters the obstacle cone [arXiv 2309.09393; collision-cone MDPI RS 12(6):975].
- **(3) Bounded admissible decel budget the frozen loco layer can absorb** — actuation-torque-
  limited braking authority; this is the exact guard against d10-B2's collision→fall conversion
  [arXiv 1903.08327].
- **Contrast (what B4 is NOT):** end-to-end LEARNED velocity-blending avoidance (Omni-Perception
  2505.19214) — deliberately rejected so any gain is attributable to the invariant construct,
  not new exposure.
- The literature gives a FORM, never a transferable coefficient; "density-invariant geometric
  speed limit" is UNNAMED in the field (the project's own hypothesis). The single clearance-
  scaling scalar + the gate's inverse-TTC threshold must be PILOTED, not borrowed.

## 2. Project conventions for this stream (program.md §12.7, verbatim)
- "Per §5 'Tuning defined by negation': **No new losses, no new paradigms, no architectural
  changes. Network core immutable. Any other hyperparameter is fair.**"
- "**Later batches re-target the current champion** = the highest-composite `complete` card
  across all streams at brainstorm time (read from the maintainer's `index.md`). Tuning still
  touches only hyperparameters, so any champion … is a legal target (grind its hyperparameters,
  not its architecture)."
- "**Eval pipeline immutability applies here too (§5)** — d10-d11 has no carveout to 'fix' eval
  bugs locally. Suspected eval bugs halt the loop…"
- §5 immutable #4 verbatim: "**Evaluation pipeline**: the six-density sweep with the fixed
  composite weighting. Only the target density varies."
- §5 tuning-by-negation verbatim: "No new losses, no new paradigms, no architectural changes.
  Network core immutable. Any other hyperparameter is fair."

## 3. Within-stream prior cards (R5)
- **d11-B1**: (horizon γ lever) — superseded; tail flat at δ0.16.
- **d11-B2**: β-mixing, composite 87.96 ± 0.83 — STAT-TIE with champion (CI overlaps), NOT a
  displacement. δ0.16 tail left flat. `complete`.
- **d11-B3** (`experiment_cards/d11/batch_3/B3.json`): clearance-gated (inverse-TTC) **BC-LABEL
  relabel** of teacher's commanded v_x, swept decel-cap fraction κ∈{1.0,0.85,0.7,0.55}, decel-
  capped to loco budget, fall-guarded. 3-seed result: winner κ0.85 = **87.09 ± 0.50** — TIE with
  champion (not a beat), **FALSIFIED** (δ0.16 = 73.0, below the 74.3 champion tail; did not rise
  ≥+4pp). Falls stayed flat (1.0%) — no collision→fall conversion.
  - **KEY B3 mechanism lesson (parts 6-7):** the relabel was provably ACTIVE yet produced NO
    closed-loop braking because its footprint COLLAPSED. The gate centre INV_TTC_CRIT=5.0/s sat
    at the **~99.8th percentile** of inverse-TTC in BOTH the δ0.04 buffer AND δ0.16 deployment →
    near-empty footprint (~0.3% of states, mean perturbation ~0.016 m/s ≈ 1% of max). BC, fed a
    label ~indistinguishable from identity over 99.7% of states, imitated ~identity → flat
    deployed reactive map. The genuine **anticipatory conflict band is clearance ~0.3–0.6 m /
    fast approach (~0.37% of states)** — early enough to brake, NOT already-in-contact. δ0.16
    failure is a **reactive braking-commitment problem**, not far-goal capture.
  - **B3 part-7 explicitly proposes B4** (kkanbu verbatim): take the policy fixed, at inference
    only wrap a density-invariant clearance-conditioned speed cap v_cap(c), monotone in clearance
    c, fired only when the approach vector points into the obstacle cone, hard-bounded to the loco
    decel budget; sweep the SINGLE clearance-scaling scalar on the six-density sweep. kkanbu's
    stated rationale: the inference cap "holds the policy fixed so any gain is unambiguously
    attributable to the invariant construct," sidesteps the coverage move (importance-weighting,
    distrusted) and the immutable-#8-barred DAgger-at-deployment-density move.

## 4. Cross-stream R5 cards relevant to this stream
- **d07-B1 = 87.28 ± 0.56** is the re-target champion (the FROZEN policy B4 wraps). Its recipe =
  privileged_rl-B0 teacher → raw-LIDAR student DAgger distillation.
- **d10-B2** (sibling tuning stream): a blunt global PPO closing-speed penalty FAILED by
  converting collisions into FALLS — the exact failure the decel-budget bound exists to prevent.
- **d10-B4 PRECEDENT (legality):** the websearch's named knob (a representation-matching NEW LOSS
  / aux head) was ruled **ILLEGAL** for a §12.7 tuning stream; kkanbu refused to "smuggle it in
  under a different name" and instead chose a genuine EXISTING DAgger scalar (`rounds`) proxying
  the same mechanism. Note the difference: a loss changes TRAINING; the B4 wrapper changes NO
  training. The cases may differ — this is the gating question to resolve, not a settled verdict.

## 5. Reopen candidates in this stream
none. (d11-B1/B2/B3 all `reopen_candidate: false`.)

## 6. What is UNKNOWN — the questions kkanbu's B4 proposal must address
1. **THE GATING LEGALITY QUESTION (§5 / §12.7):** Is an inference-only, post-hoc, clearance-
   conditioned forward-speed-cap MODULE wrapped around the FROZEN champion a LEGAL
   "tuning-by-negation" move, or is it an illegal "architectural change"/new module?
   - AGAINST: the field uniformly names this a DISTINCT runtime "safety filter"/"shield"/CBF-QP
     wrapper — never a hyperparameter of the d07 recipe. So the field itself treats it as a
     separate module.
   - FOR: it touches NO training, NO loss, NO weights, NO architecture of the policy network; the
     policy is frozen and untouched; it is deterministic eval-time post-processing of the
     commanded action, reading LIDAR geometry — arguably outside the "architecture" the negation
     protects, hence "any other … is fair."
   - PRECEDENT: d10-B4 rejected a new LOSS (a loss changes training). The wrapper changes no
     training — the cases may differ. If kkanbu/we conclude ILLEGAL, the slot must be REFRAMED to
     a legal existing knob or SKIPPED — do not smuggle an illegal module in.
2. **§5 immutable #4 (eval pipeline):** if LEGAL, confirm the cap is a POLICY-SIDE wrapper (part
   of the shipped controller stack), NOT an edit to the immutable six-density evaluator.
3. **Gate calibration (the B3 failure mode to avoid):** B3's gate fired at the ~99.8 percentile
   (near-empty). B4 must FIRE in the anticipatory band (clearance ~0.3–0.6 m, moderate inverse-
   TTC) — early enough to brake pre-contact. What is the exact cap spec, the single swept scalar,
   and the pilot grid?
4. **Falsifier:** carry B3's two-sided fall-guarded falsifier UNCHANGED — δ0.16 ≥ +4pp over the
   74.3 tail, NO give-back at δ0.12, NO regression at δ0.01–0.08, FLAT δ0.16 fall-rate, decel
   bounded to the loco budget.
