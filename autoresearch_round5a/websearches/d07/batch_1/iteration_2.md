# Iteration 2 — Stream `d07`, Batch 1

## ENOUGH (kkanbu closing statement)
> ENOUGH — but let me be precise about *why*, because there's one sub-mechanism
> here I won't let you file away too neatly. The asymmetric-AC theory result is
> exactly the distinction I care about: the privileged critic fixes the critic's
> aliasing but does NOT hand the LIDAR-only actor a density-invariant circuit.
> That is precisely my 'train-time crutch buys ID, not invariance' read, and I
> won't let the synthesis blur it — distillation plus on-policy correction makes
> the student robust at the densities it actually visits, but
> robustness-on-the-visited-tail is coverage, not the invariant circuit. Those
> remain distinct things for me; that's the Chollet worry the whole research
> rests on. So the question d07 has to answer isn't 'does the student survive
> the OOD tail' — it's whether the surviving competence is a genuinely
> density-invariant LIDAR circuit or a memorized union of densities the
> on-policy queries happened to cover.
>
> The three terms ground the mechanism well enough to propose the slot, and I
> like that d07 is cleanly distinct from the d06 warmstart angle — the on-policy
> correction at the weighted OOD failure densities, not just train density 0.04,
> is the right lever and consistent with my single-density-train /
> weighted-OOD-eval control. The one piece I'd flag for grounding, not block on,
> is the APRL-style attention/auxiliary head: that's the only component plausibly
> aimed at *inducing* density-stable features rather than just covering failure
> states, so it's the part most likely to actually buy invariance over coverage.
> If a fourth search were cheap I'd want 'density-invariant / disentangled
> obstacle representation robustness' to check whether that aux head provably
> decorrelates features from training density. Otherwise — propose d07.

(graph confidence 0.868; llm_confidence 0.86; not flagged)

## Bonus search (kkanbu's explicitly-requested 4th term)
kkanbu began with `ENOUGH` (loop closes here per protocol), but explicitly
named one cheap, high-value term it "would want" to ground the only
invariance-inducing component. Run it once before closing:

### Term 4: "density-invariant disentangled obstacle representation robustness reinforcement learning navigation"
- [2026] "Don't Freeze, Don't Crash: Extending the Safe Operating Range of
  Neural Navigation in Dense Crowds" (arXiv 2603.06729) — DIRECT hit: a
  **density-invariant observation ENCODING** (distance-sorted KNN obstacle
  slots + bounded crowd-summary scalars) that keeps input SEMANTICS stable as
  obstacle density changes, plus potential-based reward shaping with
  density-adaptive scaling; maintains collision-free performance in the
  zero-shot OOD-density regime while avoiding conservative deadlock. This is the
  "invariance over coverage" lever — an aux encoding that decorrelates features
  from training density by construction, not by query coverage.
  URL: https://arxiv.org/pdf/2603.06729
- [2025] "Dynamic Obstacle Avoidance with Bounded Rationality Adversarial RL"
  (arXiv 2503.11467) — adversarial training to extend robustness beyond the
  training obstacle distribution. URL: https://arxiv.org/abs/2503.11467
- [2025] "Autonomous navigation ... semantic segmentation guided RL"
  (Sci. Reports / PMC12824152) — auxiliary perception (segmentation) head guides
  the policy; an aux-head precedent. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12824152/

## Tooling note
WebFetch remained blanket-redirected to an unloadable context-mode tool, so
this term too is grounded only on the WebSearch engine's distilled summary
(substantive). No fabricated content; every item carries a verified URL.

## Interpretation (1-3 sentences)
kkanbu sharpened the slot's core test: d07 must distinguish a genuinely
density-INVARIANT LIDAR circuit from a memorized UNION of densities the
on-policy queries happened to cover (coverage != invariance — the Chollet
worry). The 4th search confirms a concrete invariance-inducing lever exists
(density-invariant LIDAR-slot encoding + density-adaptive reward, 2603.06729),
so the APRL-style aux head in the d07 hybrid is the component the brainstormer
should design as an explicit invariance objective AND the analysis must
disentangle from the DAgger coverage effect.
