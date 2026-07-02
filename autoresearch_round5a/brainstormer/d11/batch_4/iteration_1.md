# Iteration 1 — Stream `d11`, Batch 4

kkanbu session_id: `9d198625-1259-4d2d-ab17-706a43fd784f` (profile=scientist, learn=False)

## Prompt to kkanbu
(verbatim — the full prompt below was sent)

> You are designing ONE experiment slot for stream `d11`, batch 4 (a §12.7 TUNING-WITHIN-CONSTRAINT stream that re-targets the current cross-stream champion). I am the brainstormer; I relay context and record your decision verbatim. I do not decide — you do.
>
> === CONTEXT (summary_so_far) ===
> Champion at brainstorm time: d07-B1 = 87.28 ± 0.56, CI [86.89, 88.00] (3-seed complete). (d07-B3 tau_1.5=93.28 is single-seed only, NOT promoted → not the bar.) So d11-B4's anchor_reference = d07-B1.
>
> This batch's websearch grounded three field-recognized primitives for the B4 idea (which is YOUR OWN d11-B3 part-7 "resolving experiment"): hold the strongest deployed policy FULLY FIXED and bolt on an INFERENCE-ONLY clearance-conditioned forward-speed cap:
> (1) post-hoc CBF/safety-filter that minimally modifies a FIXED nominal policy's action at runtime, no retraining — the field NAMES it a distinct runtime component ("safety filter"/"shield"/CBF-QP wrapper), not a policy hyperparameter [arXiv 2410.11157, verified];
> (2) clearance-conditioned monotone velocity scaling + collision-cone approach-gating [arXiv 2309.09393; collision-cone MDPI RS 12(6):975];
> (3) a bounded admissible decel budget the FROZEN loco layer can absorb [arXiv 1903.08327] — the exact guard against d10-B2's collision→fall conversion.
> Contrast (what B4 is NOT): end-to-end LEARNED velocity-blending avoidance (Omni-Perception 2505.19214). The literature gives a FORM, never a transferable coefficient; the single clearance-scaling scalar and the gate threshold must be PILOTED.
>
> d11-B3 result (FALSIFIED): clearance-gated inverse-TTC BC-LABEL relabel of teacher v_x, κ swept; winner κ0.85=87.09±0.50 TIES champion (not a beat). δ0.16=73.0 (below the 74.3 champion tail; no ≥+4pp rise). Falls stayed flat (1.0%). MECHANISM LESSON (B3 parts 6-7): the relabel was provably active yet its footprint COLLAPSED — gate centre INV_TTC_CRIT=5.0/s sat at the ~99.8th percentile of inverse-TTC in BOTH the δ0.04 buffer AND δ0.16 deployment (~0.3% of states, mean perturbation ~0.016 m/s ≈1% of max), so BC imitated ~identity → flat reactive map. The genuine ANTICIPATORY conflict band is clearance ~0.3–0.6 m / fast approach (~0.37% of states). δ0.16 failure is a reactive braking-COMMITMENT problem, not far-goal capture.
>
> Sibling: d10-B2 (blunt global PPO closing-speed penalty) FAILED by converting collisions into FALLS — the decel-budget bound exists to prevent this.
>
> === THE IMMUTABLES (program.md §5 — design within these) ===
> [§5 immutables 1-8 + §12.7 tuning-by-negation, verbatim, sent in full]
>
> === THE GATING QUESTION (resolve this FIRST, before any spec) ===
> Is an INFERENCE-ONLY, post-hoc, clearance-conditioned forward-speed-cap MODULE wrapped around the FROZEN champion policy a LEGAL "tuning-by-negation" move under §5/§12.7, or is it an illegal "architectural change"/new module?
> - AGAINST (illegal): the field uniformly NAMES this construct a DISTINCT runtime "safety filter"/"shield"/CBF-QP wrapper around an arbitrary nominal policy — never a hyperparameter of the policy.
> - FOR (legal): it touches NO training, NO loss, NO weights, NO architecture of the policy network; the policy is frozen; deterministic eval-time post-processing reading LIDAR geometry — arguably outside the "architecture" the negation protects.
> - PRECEDENT: d10-B4 had a websearch-suggested NEW LOSS rejected as illegal (a loss changes TRAINING). But this wrapper changes NO training — the cases may differ.
>
> Please RULE on the gating question explicitly (LEGAL / ILLEGAL / LEGAL-ONLY-IF-REFRAMED), with reasoning, THEN return (if LEGAL) category / motivation / concrete config (exact cap spec, the single swept scalar + pilot grid, decel-budget bound, gate calibrated to fire in the anticipatory band ~0.3–0.6 m NOT B3's ~99.8 percentile, confirm POLICY-SIDE wrapper not an eval edit) / expected outcome vs d07-B1=87.28 / expected_falsification (carry B3's two-sided fall-guarded falsifier UNCHANGED) / anchor_reference. If ILLEGAL/reframe: name an existing knob or propose skipped. Do not smuggle an illegal module in.

## kkanbu response (verbatim)
RULING: LEGAL. Here's my reasoning, and I want to be precise about it because the "against" argument is conflating naming with substance. The §12.7 negation protects three things: training, losses, and the network architecture. A post-hoc, inference-only velocity cap touches none of them — no gradients, no weights, no loss, the core MLP (512,256,128) is bit-for-bit untouched. The fact that the field NAMES this a "safety filter"/"shield" is a taxonomy convenience, not a statement about what part of MY system it modifies. The d10-B4 precedent cuts the other way: a new loss was rejected because a loss changes TRAINING — that's exactly the boundary the negation guards. This wrapper changes nothing on the training side. "Any other hyperparameter is fair" plainly covers deterministic eval-time post-processing of the commanded action. So it's legal — but with one hard constraint I insist on: the cap is a POLICY-SIDE wrapper, part of the shipped controller, and it must NOT touch the six-density evaluator (§12.7 gives d11 no eval carveout). The shipped controller is what's evaluated; the evaluator stays fixed.

Now the slot. CATEGORY: inference-only clearance-gated forward-speed cap (post-hoc CBF-style shield, frozen policy). MOTIVATION: B3 taught me the lesson that actually matters here — the mechanism was provably active yet its footprint COLLAPSED because the gate centre (INV_TTC_CRIT=5.0/s) sat at the ~99.8th percentile, firing on ~0.3% of states with a ~1%-of-max perturbation. BC then imitated near-identity. The genuine anticipatory conflict band is clearance ~0.3–0.6 m with fast approach (~0.37% of states), and δ0.16 is a reactive braking-COMMITMENT failure, not far-goal capture. A frozen-policy inference cap lets me intervene DIRECTLY in that band without re-laundering the intervention through a flat BC map — it sidesteps the exact collapse B3 suffered.

CONCRETE CONFIG: v_cap(c) = v_nominal · min(1, clip((c − c_min)/(c_gate − c_min), 0, 1)) applied ONLY when the collision-cone gate fires (approach vector points into the cone of the nearest LIDAR cluster, i.e. closing along the bearing — not a pure distance gate; this is the C3BF closing-direction guard that gives zero intervention in open field, structurally protecting δ0.01–0.08). Clearance c and inverse-TTC read from the same short-range LIDAR beams the policy sees — c = min closing-bearing beam range, closing-speed = −d(range)/dt. SINGLE SWEPT SCALAR: c_gate, the clearance threshold at which the cap begins to bite — pilot grid c_gate ∈ {0.4, 0.5, 0.6} m, with c_min fixed at 0.25 m (everything else frozen). I'm calibrating c_gate to sit in the ~0.3–0.6 m anticipatory band — explicitly NOT at B3's near-empty tail; I want the gate to fire on the ~0.37% genuine-conflict states, not the ~99.8th percentile. DECEL-BUDGET BOUND: the per-step reduction v_nominal − v_cap is clamped to Δv_max = the frozen loco controller's measured absorbable decel-per-step budget (the 1903.08327 bound), so a hard cap can NEVER command a decel the loco layer can't absorb — this is the direct guard against d10-B2's collision→fall conversion.

EXPECTED OUTCOME: δ0.16 success rises ≥+4pp over the 74.3 champion tail (the anticipatory cap pre-empts the positive-vx-into-contact commitment that B3's flat map couldn't reach), composite moves above the d07-B1=87.28 bar, with δ0.16 fall-rate held FLAT by the decel-budget clamp and δ0.01–0.08 untouched because the cone-gate gives zero intervention in open field.

EXPECTED_FALSIFICATION: Hypothesis that an inference-only clearance-gated forward-speed cap closes the δ0.16 braking-commitment tail is FALSIFIED if δ0.16 success does not rise ≥+4pp over the 74.3 tail, OR there is any give-back at δ0.12, OR any regression at δ0.01–0.08, OR the δ0.16 fall-rate rises above its flat ~1.0% baseline.

ANCHOR_REFERENCE: d07-B1.

(llm_confidence 0.62–0.7; flagged=false; graph confidence 0.643)

## Immutables self-check (§4.5) — positive evidence per §5 item
1. **Perception LIDAR only**: cap reads clearance c and closing-speed from the same short-range LIDAR beams the policy already sees — no depth/camera/RGB added — OK.
2. **Locomotion frozen**: the per-step velocity reduction is CLAMPED to Δv_max = the frozen loco controller's measured absorbable decel budget; no fine-tuning, no gradients into loco; checkpoint read-only — OK.
3. **Environment fundamentals fixed**: inference-time wrapper only; physics, 30×30 m room, obstacle generation all untouched — OK.
4. **Evaluation pipeline fixed**: kkanbu EXPLICITLY insists the cap is a POLICY-SIDE wrapper (part of the shipped controller), and "it must NOT touch the six-density evaluator (§12.7 gives d11 no eval carveout)"; the six-density sweep + composite weighting stay fixed — OK.
5. **Training-data scale fixed**: inference-only — no training, no demos, no data regeneration — OK (n/a, no training).
6. **Core MLP (512,256,128) immutable**: kkanbu states "the core MLP (512,256,128) is bit-for-bit untouched"; the cap is external deterministic post-processing of the commanded action, not a network module — OK.
7. **Env = Go1NavigationForestEnvV5**: unchanged; the wrapped policy is the frozen d07-B1 trained/evaluated in V5 — OK.
8. **No curriculum**: inference-only; nothing varies across training steps because there is NO training — δ stays fixed at evaluation densities set by the immutable evaluator, not a training schedule — OK (n/a, no training).
PLUS §12.7 tuning-by-negation: kkanbu RULED LEGAL (no new loss, no new paradigm, no architectural change, core untouched); single swept scalar = c_gate ∈ {0.4,0.5,0.6} m — OK.

**Verdict: all 8 clear + gating question ruled LEGAL → proceed to break.**

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in d11)
- Extra context kkanbu requested: none
- Gating legality question: RESOLVED — kkanbu ruled LEGAL (policy-side wrapper, evaluator untouched)
