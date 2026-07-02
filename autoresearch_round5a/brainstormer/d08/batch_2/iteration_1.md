# Iteration 1 — Stream `d08`, Batch 2

## Prompt to kkanbu
You are designing the SINGLE experiment slot for stream `d08` (totally-new-idea, ANCHORLESS), batch 2 (Round 5a). This is a within-stream follow-on to d08-B1, which you previously designed and which was decisively FALSIFIED. Below is the full context, then the immutables you must respect, then the question.

=== CONTEXT (summary_so_far) ===
d08-B1: InfoNCE contrastive density-invariance auxiliary above the frozen (512,256,128) core on a LIDAR-Attention BC student. Positives = re-raycast LIDAR of a COUNT-perturbed (uniform[0,0.5] obstacle drop/add) copy of the SAME δ=0.04 scene. Falsifier: vs matched no-aux arm on the OOD-weighted six-density composite.
RESULT: FALSIFIED. aux composite 34.22 vs noaux 83.06 (-48.8 pp, single-seed). Collision-dominated and GLOBAL (already -30 pp at δ=0.01, widening to -54 pp at δ=0.16), NOT OOD-localized.
MECHANISM (strongly supported by your 3-turn analysis): the count-perturbation positives genuinely move nearest-obstacle clearance (mean |Δclearance| = 0.332 m), so "invariance to count" geometrically ENTAILS "invariance to clearance" — the exact safety signal collision avoidance reads. Probe R² on nearest-obstacle-dist collapsed 0.417 (noaux) → 0.018 (aux); the braking law INVERTED (peak vx 1.079 at the closest 0–0.2 m bin); aux spent 4.5x more time in the <0.3 m danger zone. The entangled slice is NARROW: clearance is frac~0.000 of the InfoNCE displacement energy and corr(Δe·ŵ, Δclearance)=0.828 in the healthy noaux embedding — identifiable, in principle excisable.
YOUR B2 THESIS (card part 7, your own words): "can I get the count/far-clutter invariance I actually wanted WITHOUT touching the clearance axis? … clearance-preserving positives that perturb only the far / non-k-nearest obstacles so Delta-clearance -> 0 by construction … Lever (1) is the load-bearing scientific control here; (3) [checkpoint selection] is a confound I'd fix regardless … I'd hold the falsifier two-sided: clearance-preserving positives must recover the OOD-dense gain AND keep the probe R² on nearest-obstacle-dist intact, or the 'it's just the target' explanation dies."

WEBSEARCH (batch-2) grounding:
- The B1 failure has a canonical name: contrastive FEATURE SUPPRESSION / shortcut solutions (Robinson et al. NeurIPS 2021). InfoNCE keeps the minimal instance-discrimination feature and suppresses entangled task-relevant axes. B2 is literature-backed.
- Clearance-preserving positives have 3 convergent routes: (a) selective augmentation (Robinson) — vary ONLY the nuisance axis, i.e. perturb only FAR / non-k-nearest obstacles so the k-nearest set + nearest clearance are unchanged BY CONSTRUCTION; (b) a principled "safe to perturb?" criterion (Action-Bisimulation, arXiv 2403.16369) — perturb only obstacles whose add/removal does NOT change the agent's immediate transition (= background / dynamics-irrelevant); preserve near / dynamics-relevant (foreground). This DEFINES "far" non-arbitrarily rather than a hand-picked radius; (c) equivariance contingency (Structured-Contrastive / CIPER) — route clearance into a variant/equivariant branch the invariance term never collapses — IF pure positive-construction still leaks.
- Model-selection fix: do NOT select best/ on clearance-blind BC val loss (B1's banked best/ at step 586k sat in the clearance-collapsed regime; clearance R² peaked ~step 250k). Build a clearance-probe-gated selector (checkpoint maximizing nearest-obstacle-dist probe R², or a closed-loop collision proxy). No direct prior art expected — construct it. Fix REGARDLESS of the positive redesign.
- Engineering note from B1: per-step EAGER re-raycast made the aux arm ~30–50x slower (~32 h wall); jitted re-raycast NaNs on h200. A jit-free lever exists: PRECOMPUTE OFFLINE a bank of K perturbed re-raycast views per episode, sample positives from that bank each step (minor science change: finite augmentation set vs fresh-every-step).

=== IMMUTABLES (program.md §5 — your proposal MUST respect all 8; do not vary any) ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos (canonical v5_clean dataset); no 10× scale-up. Derived/augmented views BUILT FROM v5_clean are allowed (the positives build from it).
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR/warmup/batch/exploration noise) are NOT curriculum and are permitted.
anchor_reference = null (d08 is anchorless, §12.6 / ADR 0009).

=== QUESTION ===
Propose ONE experiment for d08-B2 — the totally-new-idea follow-on that tests whether clearance-preserving positives rescue the contrastive density-invariance auxiliary. The single load-bearing scientific axis is the POSITIVE-CONSTRUCTION operator (clearance-preserving positives) vs B1's count-perturbation positives; the contrastive aux is RE-ENABLED but with the fixed positives. Please return:
1. CATEGORY — a short tag.
2. MOTIVATION — in your own voice.
3. CONCRETE CONFIG — the exact clearance-preserving-positive construction. CRITICALLY, resolve: which "far" definition do you want for THIS single-axis slot — (a) a hand-picked radius / fixed k-nearest cutoff (simpler), or (b) the Action-Bisimulation dynamics-relevance criterion (principled)? Pick ONE; the other is future work. State which, and why. Also state: the arms (aux-with-clearance-preserving-positives vs the matched no-aux baseline — and whether you also want a B1-style count-perturbation arm for direct contrast); the checkpoint-selection fix and exactly HOW you keep it SEPARABLE/attributable from the positive-construction change; whether route (c) equivariance is in-scope or strictly future-work fallback; and whether to adopt the offline precomputed-bank engineering lever.
4. EXPECTED OUTCOME — which metric moves, by how much, why (d08 is anchorless — frame vs the matched no-aux baseline and vs B1's -48.8 pp).
5. EXPECTED_FALSIFICATION — one sentence, TWO-SIDED: B2 wins only if BOTH (a) the OOD-dense composite gain appears over the matched no-aux baseline AND (b) the nearest-obstacle-dist probe R² stays intact (≈ noaux 0.417, not collapsed). Phrase it as "Hypothesis H about stream d08 is FALSIFIED if …".
If you need more context, say what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

## kkanbu response (verbatim; TRUNCATED by the 1024-token default at "Holding the selector" — continued in iteration_2)
CATEGORY: clearance-preserving contrastive positives (selective-augmentation excision of the entangled clearance axis).

MOTIVATION: B1 didn't fail because contrastive density-invariance is wrong — it failed because my positive-construction operator was sloppy. Count-perturbation genuinely moves nearest clearance by 0.332 m, so 'invariance to count' geometrically entailed 'invariance to clearance,' and InfoNCE — being a shortcut-seeker — happily suppressed the exact safety axis collision avoidance reads (probe R² 0.417→0.018, braking law inverted). The mechanism analysis told me the entangled slice is NARROW and identifiable (clearance is frac~0.000 of displacement energy, corr 0.828 in the healthy embedding). That's the whole point: it's excisable BY CONSTRUCTION. The question I actually want answered is the clean two-sided one — can I get the far-clutter/count invariance I wanted WITHOUT touching clearance? This is the load-bearing scientific control, and it's exactly the kind of deliberate-constraint experiment I trust: hold the operator as the single axis, let the surviving (or dying) gain be attributable to it alone.

CONCRETE CONFIG. 'Far' definition: I pick (a), the fixed k-nearest cutoff — perturb (drop/add via uniform[0,0.5]) ONLY obstacles outside the k-nearest set, so the k-nearest set and the nearest clearance are unchanged by construction; re-raycast as before. I want (a) for THIS slot precisely because it makes Δclearance→0 a CONSTRUCTED, verifiable, geometric guarantee — I can measure |Δclearance| in the positive bank and confirm it's ~0 before I trust any result. The Action-Bisimulation dynamics-relevance criterion (b) is more principled and non-arbitrary, and it's the right answer eventually, but it introduces a learned/estimated 'safe to perturb?' judgment that becomes a SECOND moving part confounding the operator I'm trying to isolate. One axis at a time — (b) is future work, and it's the natural next slot if (a) wins or leaks at the cutoff boundary. ARMS: three — (1) aux with clearance-preserving positives, (2) matched no-aux baseline, (3) B1-style count-perturbation aux arm. I want arm (3) as the direct contrast — without it I can't cleanly say the rescue came from clearance-preservation rather than from any incidental recipe change since B1; it's the negative control that makes the operator the attributable variable. CHECKPOINT FIX, kept separable: I fix it REGARDLESS — this is the confound I'd correct anyway — and I keep it attributable by reporting probe R² and composite under BOTH selectors (old clearance-blind BC-val AND the new clearance-probe-gated selector that maximizes nearest-obstacle-dist probe R²) for ALL THREE arms. Holding the selector [TRUNCATED — token cap]

(graph-confidence 0.625 / llm-confidence 0.70, not flagged. session 81d02cfe-5ad8-45c3-a681-2d5e904e1ab5)

## Status
- Slot covered: partial (truncated mid-sentence by token cap; substance continued in iteration_2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist for d08)
- Extra context kkanbu requested: none (it answered directly)
